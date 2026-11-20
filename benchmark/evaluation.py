"""Brain MRI CNN benchmark: evaluation."""

from __future__ import annotations

from .common import *
from .dataset import *
from .engine import *

def checked_study(out):
    cfg = json_read(out / "protocol.json")
    if any(not (run_folder(out, cfg, name, seed) / "completed.json").exists()
           for name, seed in planned_runs(cfg)):
        raise ValueError("Finish the prespecified study runs before final testing.")
    dataset, roots, rows = dataset_records(out, verify=True)
    if dataset["manifest_sha256"] != cfg["manifest_sha256"]:
        raise ValueError("The training protocol and test manifest do not match.")
    if cfg["script_sha256"] not in (COMPATIBLE_TRAINING_SCRIPTS | {script_digest()}):
        raise ValueError("Use the same script version for training and final testing.")
    return cfg, roots, rows["test"]


def load_checkpoint(name, folder, device):
    import torch

    weights = torch.load(folder / "final_weights.pt", map_location="cpu", weights_only=True)
    model = build_model(name, len(CLASSES))
    model.load_state_dict(weights)
    del weights
    return model.to(device)


def test(args):
    import torch

    cfg, roots, test_rows = checked_study(args.out)
    device = resolve_device(args.device)
    if cfg["deterministic"]:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(cfg["deterministic"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = cfg["deterministic"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.threads:
        torch.set_num_threads(args.threads)
    test_config = {"device": str(device), "torch": str(torch.__version__),
                   "threads": torch.get_num_threads()}
    test_config_path = args.out / "test_protocol.json"
    if test_config_path.exists() and json_read(test_config_path) != test_config:
        raise ValueError("Resume final testing with its original device, PyTorch version and thread settings.")
    json_write(test_config_path, test_config)
    for name, seed in planned_runs(cfg):
        folder = run_folder(args.out, cfg, name, seed)
        if (folder / "test_metrics.json").exists():
            continue
        model = load_checkpoint(name, folder, device)
        loader = make_loaders({"test": test_rows}, roots, cfg, seed, device.type == "cuda")["test"]
        stats, labels, probs = epoch_pass(model, loader, torch.nn.CrossEntropyLoss(), device, collect=True)
        metrics = score_test(folder, test_rows, labels, probs)
        json_write(folder / "test_metrics.json", {**metrics, "test_loss": stats["loss"],
                                                  "test_images": stats["samples"]})
        print(f"Tested {name} seed={seed} | accuracy={metrics['accuracy']:.4f}", flush=True)
        del model, loader
        if device.type == "cuda":
            torch.cuda.empty_cache()


def cam_examples(test_rows, sample_seed):
    examples = []
    for label in CLASSES:
        pool = [row for row in test_rows if row["label"] == label]
        if not pool:
            raise ValueError(f"No test image for Grad-CAM class {label}.")
        # Path-based random ranking is independent of predictions and manifest order.
        examples.append(min(pool, key=lambda row: hashlib.sha256(
            f"{sample_seed}:{row['path']}".encode("utf-8")
        ).digest()))
    return examples


def gradcam_map(model, layer_path, image):
    import torch
    import torch.nn.functional as F

    feature = []
    hook = model.get_submodule(layer_path).register_forward_hook(
        lambda _module, _inputs, output: feature.append(output)
    )
    try:
        with torch.enable_grad():
            logits = model(image.detach().requires_grad_(True))
            if len(feature) != 1 or feature[0].ndim != 4:
                raise RuntimeError(f"Grad-CAM expected one spatial feature map from {layer_path}.")
            prediction = int(logits.argmax(dim=1).item())
            probability = float(logits.detach().softmax(dim=1)[0, prediction].item())
            activation = feature[0]
            gradient, = torch.autograd.grad(logits[0, prediction], activation)
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            if not torch.isfinite(cam).all() or not math.isfinite(probability):
                raise RuntimeError(f"Non-finite Grad-CAM output from {layer_path}.")
            cam = cam.detach().cpu().numpy()
            spread = float(cam.max() - cam.min())
            normalized = (cam - cam.min()) / spread if spread > 0 else np.zeros_like(cam)
            return normalized, prediction, probability, spread > 0
    finally:
        hook.remove()


def save_gradcam_figure(folder, names, examples, originals, panels, seed):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    plt = plt_module()
    cmap = plt.get_cmap("inferno")
    correct_color, incorrect_color = "#17654e", "#a62f40"
    fig, axes = plt.subplots(len(examples), len(names) + 1,
                             figsize=(max(7.2, 1.36 * (len(names) + 1) + 0.8), 7.35),
                             squeeze=False)
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.16, top=0.86, wspace=0.11, hspace=0.32)
    fig.text(0.095, 0.965, f"Grad-CAM visualizations of the {len(names)} CNN models",
             fontsize=16, weight="bold", color="#17243a", va="top")
    fig.text(0.095, 0.916, f"Brain tumor classification  |  Training seed {seed}  |  "
             "Same held-out MRI per row", fontsize=10, color="#40516a", va="top")
    for j, name in enumerate(("Input MRI", *names)):
        axes[0, j].set_title(name, fontsize=8, weight="bold", color="#17243a", pad=6)
    for i, (row, original) in enumerate(zip(examples, originals)):
        label = row["label"]
        axes[i, 0].set_ylabel(CLASS_TITLES[label], rotation=0, labelpad=9, va="center",
                              ha="right", fontsize=9, weight="bold", color="#17243a")
        for j, ax in enumerate(axes[i]):
            ax.imshow(original, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#9ba7b6")
                spine.set_linewidth(0.7)
            if j == 0:
                continue
            cam, prediction, probability, nonconstant = panels[names[j - 1], i]
            predicted_label = CLASSES[prediction]
            color = correct_color if predicted_label == label else incorrect_color
            ax.imshow(cam, cmap=cmap, vmin=0, vmax=1, alpha=0.66 * cam, interpolation="nearest")
            for spine in ax.spines.values():
                spine.set_color(color)
                spine.set_linewidth(1.1)
            detail = f"{CLASS_TITLES[predicted_label]}  {probability:.0%}"
            if not nonconstant:
                detail += " *"
            ax.set_xlabel(detail, fontsize=8, color=color, labelpad=3)
    fig.legend(handles=[
        Line2D([0], [0], color=correct_color, lw=2, label="Correct prediction"),
        Line2D([0], [0], color=incorrect_color, lw=2, label="Incorrect prediction"),
    ], loc="lower left", bbox_to_anchor=(0.091, 0.066), frameon=False, ncol=2, fontsize=8)
    cax = fig.add_axes((0.73, 0.094, 0.22, 0.012))
    colorbar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=cax,
                           orientation="horizontal", ticks=[0, 1])
    colorbar.ax.tick_params(labelsize=8)
    colorbar.set_label("Relative activation per image", fontsize=8, labelpad=1)
    note = "Maps target the predicted class and are normalized separately for each panel."
    if any(not panel[3] for panel in panels.values()):
        note += "  * No spatial variation in the positive map."
    fig.text(0.095, 0.035, note, fontsize=8, color="#40516a")
    stem = "gradcam_10_cnn_models" if len(names) == 10 else "gradcam_cnn_models"
    fig.savefig(folder / f"{stem}.png", dpi=300, facecolor="white")
    fig.savefig(folder / f"{stem}.pdf", dpi=300, facecolor="white")
    plt.close(fig)


def gradcam(args):
    import torch
    from PIL import Image, ImageOps
    from torchvision.transforms import Resize

    cfg, roots, test_rows = checked_study(args.out)
    if args.seed not in cfg["seeds"]:
        raise ValueError(f"Grad-CAM seed must be one of the trained seeds: {cfg['seeds']}.")
    if any(not (run_folder(args.out, cfg, name, seed) / "test_metrics.json").is_file()
           for name, seed in planned_runs(cfg)):
        raise ValueError("Run the final test before generating Grad-CAM.")
    device = resolve_device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    examples = cam_examples(test_rows, args.sample_seed)
    transform = image_transform()
    resize = Resize((224, 224))
    inputs, originals = [], []
    for row in examples:
        with Image.open(roots[row["source"]] / row["path"]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            inputs.append(transform(image).unsqueeze(0).to(device))
            originals.append(np.array(resize(image).convert("L")))
    panels, records = {}, []
    names = cfg["models"]
    for name in names:
        folder = run_folder(args.out, cfg, name, args.seed)
        model = load_checkpoint(name, folder, device).eval().requires_grad_(False)
        layer = CAM_LAYERS[name]
        for i, (row, image) in enumerate(zip(examples, inputs)):
            panel = gradcam_map(model, layer, image)
            panels[name, i] = panel
            _, prediction, probability, nonconstant = panel
            records.append({
                "model": name, "seed": args.seed, "test_path": row["path"], "true_class": row["label"],
                "predicted_class": CLASSES[prediction], "probability": probability,
                "correct": CLASSES[prediction] == row["label"], "target_layer": layer,
                "target_class": CLASSES[prediction], "nonconstant_map": nonconstant,
            })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"Grad-CAM: {name}", flush=True)
    out = args.out / "gradcam" / f"seed_{args.seed}_samples_{args.sample_seed}"
    out.mkdir(parents=True, exist_ok=True)
    save_gradcam_figure(out, names, examples, originals, panels, args.seed)
    csv_write(out / "gradcam_predictions.csv", records)
    json_write(out / "gradcam_protocol.json", {
        "manifest_sha256": cfg["manifest_sha256"], "training_seed": args.seed,
        "sample_seed": args.sample_seed, "sample_selection": "One per true class by seeded path hash.",
        "target": "Predicted class logit", "normalization": "Per-image min–max after ReLU and upsampling",
        "target_layers": {name: CAM_LAYERS[name] for name in names},
        "test_paths": {row["label"]: row["path"] for row in examples},
        "device": str(device), "torch": str(torch.__version__),
    })
    print(f"Grad-CAM figure: {out}")
