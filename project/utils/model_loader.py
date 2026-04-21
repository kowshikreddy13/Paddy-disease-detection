import os
import numpy as np
from PIL import Image


class ModelEnsemble:
    def __init__(self, cnn_path=None, vit_path=None, device='cpu', class_names=None):
        self.cnn_path = cnn_path
        self.vit_path = vit_path
        self.device = device
        self.cnn = None
        self.vit = None
        self.class_names = class_names
        if not self.class_names:
            candidates = []
            if self.cnn_path:
                candidates.append(os.path.join(os.path.dirname(self.cnn_path), 'class_names.json'))
                candidates.append(os.path.join(os.path.dirname(self.cnn_path), 'class_names.txt'))
            if self.vit_path:
                candidates.append(os.path.join(os.path.dirname(self.vit_path), 'class_names.json'))
                candidates.append(os.path.join(os.path.dirname(self.vit_path), 'class_names.txt'))

            loaded = False
            for p in candidates:
                try:
                    if os.path.exists(p):
                        if p.lower().endswith('.json'):
                            import json
                            with open(p, 'r', encoding='utf-8') as fh:
                                data = json.load(fh)
                                if isinstance(data, list):
                                    self.class_names = data
                                    loaded = True
                                    break
                        else:
                            
                            with open(p, 'r', encoding='utf-8') as fh:
                                lines = [l.strip() for l in fh.readlines() if l.strip()]
                                if lines:
                                    self.class_names = lines
                                    loaded = True
                                    break
                except Exception:
                    continue

            if not loaded:
                
                self.class_names = []
        self._load_models()

    def _load_models(self):
        
        if self.cnn_path and os.path.exists(self.cnn_path):
            try:
                import tensorflow as tf
                from tensorflow.keras.models import load_model

                self.cnn = load_model(self.cnn_path)
            except Exception as e:
                self.cnn = None
                print('Warning: Failed to load CNN model:', e)
        else:
            print('CNN model not found at', self.cnn_path)

        if self.vit_path and os.path.exists(self.vit_path):
            try:
                import torch
                
                try:
                    self.vit = torch.jit.load(self.vit_path, map_location=self.device)
                    self.vit.eval()
                    self.vit.to(self.device)
                except Exception:
                    
                    loaded = torch.load(self.vit_path, map_location=self.device)
                    
                    if hasattr(loaded, 'eval'):
                        self.vit = loaded
                        self.vit.eval()
                        self.vit.to(self.device)
                    else:
                        
                        state_dict = None
                        if isinstance(loaded, dict):
                            if 'state_dict' in loaded and isinstance(loaded['state_dict'], dict):
                                state_dict = loaded['state_dict']
                            else:
                                state_dict = loaded

                        if isinstance(state_dict, dict):
                            # remove 'module.' prefix if present
                            new_sd = {}
                            for k, v in state_dict.items():
                                nk = k
                                if nk.startswith('module.'):
                                    nk = nk[len('module.'):]
                                new_sd[nk] = v

                            
                            # Enforce 10 classes for this specific project
                            out_features = 10

                            # try to infer embed dim and choose matching timm ViT variant
                            embed_dim = None
                            if 'patch_embed.proj.weight' in new_sd:
                                pw = new_sd['patch_embed.proj.weight']
                                try:
                                    embed_dim = int(pw.shape[0])
                                except Exception:
                                    embed_dim = None

                            # map embed_dim to timm model name
                            model_candidates = []
                            if embed_dim == 768:
                                model_candidates = ['vit_base_patch16_224']
                            elif embed_dim == 384:
                                model_candidates = ['vit_small_patch16_224']
                            elif embed_dim == 192:
                                model_candidates = ['vit_tiny_patch16_224']
                            else:
                                # fallback try common variants (base first)
                                model_candidates = ['vit_base_patch16_224', 'vit_small_patch16_224', 'vit_tiny_patch16_224']

                            try:
                                import timm
                                tried = False
                                for model_name in model_candidates:
                                    try:
                                        # Construct the same ViT variant used during training.
                                        # Use pretrained=False to avoid loading ImageNet weights, 
                                        # so the head is random initialized with correct num_classes.
                                        m = timm.create_model(model_name, pretrained=False, num_classes=out_features)
                                        try:
                                            m.load_state_dict(new_sd, strict=False)
                                        except Exception as le:
                                            # non-fatal: print mismatch details but continue
                                            print(f'Warning: load_state_dict raised for {model_name}:', le)

                                        m.eval()
                                        m.to(self.device)

                                        # Try to convert to a scripted module for faster, portable inference.
                                        # Try scripting/tracing, but if that alters the forward
                                        # signature unexpectedly, fall back to the original module.
                                        try:
                                            scripted = torch.jit.script(m.cpu())
                                            # quick check: run a dummy forward to ensure output shape matches num_classes
                                            try:
                                                with torch.no_grad():
                                                    out = scripted(torch.zeros((1,3,224,224)))
                                                if hasattr(out, 'shape') and out.shape[-1] == out_features:
                                                    self.vit = scripted.to(self.device)
                                                    print(f'Info: Reconstructed and scripted ViT using {model_name}.')
                                                else:
                                                    raise RuntimeError('Scripted ViT forward did not return class logits')
                                            except Exception:
                                                raise
                                        except Exception:
                                            try:
                                                example = torch.zeros((1, 3, 224, 224))
                                                traced = torch.jit.trace(m.cpu(), example)
                                                with torch.no_grad():
                                                    out = traced(example)
                                                if hasattr(out, 'shape') and out.shape[-1] == out_features:
                                                    self.vit = traced.to(self.device)
                                                    print(f'Info: Reconstructed and traced ViT using {model_name}.')
                                                else:
                                                    raise RuntimeError('Traced ViT forward did not return class logits')
                                            except Exception:
                                                # Fall back to the original nn.Module instance
                                                self.vit = m
                                                print(f'Info: Reconstructed ViT (non-scripted) using {model_name}.')

                                        tried = True
                                        break
                                    except Exception as e:
                                        print(f'Info: timm attempt {model_name} failed with: {e}')
                                        continue
                                if not tried:
                                    print('Warning: Could not reconstruct ViT architecture from state_dict using timm.')
                            except Exception as e:
                                print('Warning: timm not available or failed to create model:', e)
                        else:
                            print('Warning: ViT model appears to be a state_dict; full model object required.')
            except Exception as e:
                self.vit = None
                print('Warning: Failed to load ViT model:', e)
        else:
            print('ViT model not found at', self.vit_path)

    def preprocess_cnn(self, image_path):
        from tensorflow.keras.preprocessing.image import img_to_array

        img = Image.open(image_path).convert('RGB')
        img = img.resize((224, 224), Image.BILINEAR)
        arr = img_to_array(img).astype('float32') / 255.0
        return np.expand_dims(arr, axis=0)

    def preprocess_vit(self, image_path):
        try:
            import torch
            from torchvision import transforms
        except Exception:
            raise RuntimeError('torch and torchvision are required for ViT preprocessing')

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        img = Image.open(image_path).convert('RGB')
        tensor = transform(img).to(self.device)
        return tensor.unsqueeze(0)

    def _softmax(self, x):
        e_x = np.exp(x - np.max(x))
        return e_x / e_x.sum(axis=-1, keepdims=True)

    def get_model_info(self):
        """Return information about loaded models: output sizes and current class names."""
        info = {'cnn': None, 'vit': None, 'class_names_count': len(self.class_names)}
        # infer cnn output size
        if self.cnn is not None:
            try:
                dummy = np.zeros((1, 224, 224, 3), dtype='float32')
                preds = self.cnn.predict(dummy)
                if preds is not None:
                    arr = np.array(preds)
                    info['cnn'] = {'output_shape': list(arr.shape)}
            except Exception as e:
                info['cnn'] = {'error': str(e)}

        if self.vit is not None:
            try:
                import torch
                from torchvision import transforms
                dummy = torch.zeros((1, 3, 224, 224), device=self.device)
                with torch.no_grad():
                    out = self.vit(dummy)
                if out is not None:
                    o = out.cpu().numpy()
                    info['vit'] = {'output_shape': list(o.shape)}
            except Exception as e:
                info['vit'] = {'error': str(e)}

        return info

    def predict(self, image_path, weights=(0.6, 0.4)):
        cnn_probs = None
        vit_probs = None

        # CNN prediction
        if self.cnn is not None:
            try:
                x = self.preprocess_cnn(image_path)
                preds = self.cnn.predict(x)
                if preds.ndim == 2 and preds.shape[0] == 1:
                    preds = preds[0]
                preds = np.array(preds, dtype=float)
                # Heuristic normalization:
                # - If outputs are already probabilities that sum ~1, keep them.
                # - Otherwise apply softmax to convert logits/percentages to probabilities.
                s = float(preds.sum())
                m = float(preds.max())
                if not (np.isclose(s, 1.0, atol=1e-3) or (s > 0.9 and s < 1.1)):
                    # Heuristics:
                    # - If outputs sum close to 100, treat as percentages and normalize by sum.
                    # - Otherwise if values look like logits (large max or sum), apply softmax.
                    if 50.0 <= s <= 1000.0:
                        preds = preds / s if s != 0 else preds
                    elif s > 1.5 or m > 1.5:
                        preds = self._softmax(preds)
                    else:
                        preds = preds / s if s != 0 else self._softmax(preds)
                cnn_probs = np.array(preds, dtype=float)
            except Exception as e:
                print('CNN prediction failed:', e)

        # ViT prediction
        if self.vit is not None:
            try:
                import torch
                input_t = self.preprocess_vit(image_path)
                with torch.no_grad():
                    out = self.vit(input_t)
                    if isinstance(out, (list, tuple)):
                        out = out[0]
                    out = out.cpu().numpy()
                    if out.ndim == 2 and out.shape[0] == 1:
                        out = out[0]
                    out = np.array(out, dtype=float)
                    s = float(out.sum())
                    m = float(out.max())
                    if not (np.isclose(s, 1.0, atol=1e-3) or (s > 0.9 and s < 1.1)):
                        if 50.0 <= s <= 1000.0:
                            out = out / s if s != 0 else out
                        elif s > 1.5 or m > 1.5:
                            out = self._softmax(out)
                        else:
                            out = out / s if s != 0 else self._softmax(out)
                    vit_probs = np.array(out, dtype=float)
            except Exception as e:
                print('ViT prediction failed:', e)

        # Combine
        if cnn_probs is None and vit_probs is None:
            raise RuntimeError('No models available for prediction')

        if cnn_probs is None:
            final = vit_probs
        elif vit_probs is None:
            final = cnn_probs
        else:
            # align sizes if necessary
            if cnn_probs.shape != vit_probs.shape:
                m = min(cnn_probs.size, vit_probs.size)
                cnn_probs = cnn_probs[:m]
                vit_probs = vit_probs[:m]
            final = weights[0] * cnn_probs + weights[1] * vit_probs

        idx = int(np.argmax(final))
        prob = float(final[idx])
        label = self.class_names[idx] if idx < len(self.class_names) else f'class_{idx}'
        return label, prob

    def predict_probs(self, image_path, weights=(0.6, 0.4)):
        """Return raw per-model probabilities and final ensemble probabilities."""
        cnn_probs = None
        vit_probs = None

        # CNN
        if self.cnn is not None:
            try:
                x = self.preprocess_cnn(image_path)
                preds = self.cnn.predict(x)
                if preds.ndim == 2 and preds.shape[0] == 1:
                    preds = preds[0]
                preds = np.array(preds, dtype=float)
                s = float(preds.sum())
                m = float(preds.max())
                if not (np.isclose(s, 1.0, atol=1e-3) or (s > 0.9 and s < 1.1)):
                    if s > 1.5 or m > 1.5:
                        preds = self._softmax(preds)
                    else:
                        preds = preds / s if s != 0 else self._softmax(preds)
                cnn_probs = np.array(preds, dtype=float).tolist()
            except Exception as e:
                print('CNN prediction failed:', e)

        # ViT
        if self.vit is not None:
            try:
                import torch
                input_t = self.preprocess_vit(image_path)
                with torch.no_grad():
                    out = self.vit(input_t)
                    if isinstance(out, (list, tuple)):
                        out = out[0]
                    out = out.cpu().numpy()
                    if out.ndim == 2 and out.shape[0] == 1:
                        out = out[0]
                    out = np.array(out, dtype=float)
                    s = float(out.sum())
                    m = float(out.max())
                    if not (np.isclose(s, 1.0, atol=1e-3) or (s > 0.9 and s < 1.1)):
                        if s > 1.5 or m > 1.5:
                            out = self._softmax(out)
                        else:
                            out = out / s if s != 0 else self._softmax(out)
                    vit_probs = np.array(out, dtype=float).tolist()
            except Exception as e:
                print('ViT prediction failed:', e)

        # Combine
        if cnn_probs is None and vit_probs is None:
            raise RuntimeError('No models available for prediction')

        # Convert to numpy arrays for combining
        if cnn_probs is not None:
            cnn_arr = np.array(cnn_probs, dtype=float)
        else:
            cnn_arr = None
        if vit_probs is not None:
            vit_arr = np.array(vit_probs, dtype=float)
        else:
            vit_arr = None
        # Also capture raw outputs before normalization for debugging
        cnn_raw = None
        vit_raw = None
        try:
            if self.cnn is not None:
                x = self.preprocess_cnn(image_path)
                r = self.cnn.predict(x)
                cnn_raw = np.array(r).flatten().tolist()
        except Exception:
            cnn_raw = None
        try:
            if self.vit is not None:
                import torch
                input_t = self.preprocess_vit(image_path)
                with torch.no_grad():
                    out = self.vit(input_t)
                    if isinstance(out, (list, tuple)):
                        out = out[0]
                    out = out.cpu().numpy()
                    vit_raw = np.array(out).flatten().tolist()
        except Exception:
            vit_raw = None

        # Combine
        if cnn_arr is None:
            final_arr = vit_arr
        elif vit_arr is None:
            final_arr = cnn_arr
        else:
            # align sizes if necessary
            if cnn_arr.shape != vit_arr.shape:
                mlen = min(cnn_arr.size, vit_arr.size)
                cnn_arr = cnn_arr[:mlen]
                vit_arr = vit_arr[:mlen]
            final_arr = (weights[0] * cnn_arr) + (weights[1] * vit_arr)

        # Ensure final_arr sums to 1 (normalize if necessary)
        if final_arr is None:
            raise RuntimeError('Failed to compute final probabilities')
        final_sum = float(np.sum(final_arr))
        if not np.isclose(final_sum, 1.0, atol=1e-3):
            if final_sum != 0:
                final_arr = final_arr / final_sum
            else:
                final_arr = self._softmax(final_arr)

        idx = int(np.argmax(final_arr))
        prob = float(final_arr[idx])
        label = self.class_names[idx] if idx < len(self.class_names) and len(self.class_names) > 0 else f'class_{idx}'

        return {
            'cnn_probs': cnn_arr.tolist() if cnn_arr is not None else None,
            'vit_probs': vit_arr.tolist() if vit_arr is not None else None,
            'final_probs': final_arr.tolist(),
            'label': label,
            'confidence': prob,
            'cnn_raw': cnn_raw,
            'vit_raw': vit_raw,
        }

    def get_recommendations(self, label):
        """Return treatment and management recommendations for a given disease label.

        This is a small, editable lookup used by the web UI. Update entries
        to match local agronomic guidance.
        """
        recs = {
            'Bacterial Leaf Blight': [
                'Use clean seed and resistant varieties when available.',
                'Avoid excessive nitrogen; manage water levels and drainage.',
                'Apply approved bactericides where recommended by extension services.'
            ],
            'Bacterial Leaf Streak': [
                'Remove and burn infected residues after harvest.',
                'Use tolerant varieties and ensure proper field sanitation.',
                'Avoid overhead irrigation to reduce spread.'
            ],
            'Bacterial Panicle Blight': [
                'Implement crop rotation and avoid high nitrogen late in season.',
                'Use certified seed and monitor weather conditions at heading.',
                'Consult local extension for appropriate bactericide options.'
            ],
            'Leaf Blast': [
                'Apply recommended fungicides early following label rates.',
                'Use resistant varieties and avoid dense planting.',
                'Maintain good drainage and reduce humidity in canopy.'
            ],
            'Brown Spot': [
                'Remove and dispose of severely infected leaves.',
                'Apply recommended fungicides where necessary.',
                'Avoid over-fertilization with nitrogen; improve air flow.'
            ],
            'Dead Heart': [
                'Monitor for stem borer activity; use pheromone or light traps.',
                'Apply insecticides targeting early larval stages if thresholds exceeded.',
                'Maintain healthy crop vigor and remove heavily infested hills.'
            ],
            'Downy Mildew': [
                'Ensure good drainage and avoid excessive humidity.',
                'Use seed treatments and resistant varieties if available.',
                'Apply recommended fungicides where local guidance permits.'
            ],
            'Hispa': [
                'Monitor fields for adult beetles and larvae.',
                'Apply recommended insecticides targeting Hispa life stages.',
                'Remove heavily infested plants and maintain healthy crop vigor.'
            ],
            'Healthy': [
                'No treatment required. Continue good agronomic practices.',
                'Monitor regularly and maintain balanced nutrition and irrigation.'
            ],
            'Tungro': [
                'Control vector (leafhopper) populations using approved insecticides.',
                'Use virus-free seedlings and resistant varieties where available.',
                'Remove infected plants to reduce virus spread.'
            ]
        }
        # return generic message if label not found
        return recs.get(label, ['No recommendations available for this label.'])
