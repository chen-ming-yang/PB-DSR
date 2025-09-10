import torch
from fairseq import checkpoint_utils, tasks, utils
from fairseq.logging import metrics

def load_task_and_model(cfg, checkpoint_path):
    # 1. 初始化任务
    task = tasks.setup_task(cfg.task)

    # 2. 加载模型
    models, saved_cfg, task_state = checkpoint_utils.load_model_ensemble_and_task(
        [checkpoint_path],
        task=task,
    )
    model = models[0]
    model.eval()
    if torch.cuda.is_available():
        model.cuda()

    # 3. 加载测试集
    task.load_dataset("test")

    return task, model

def inference(task, model, max_tokens=4000000):
    dataset = task.dataset("test")
    itr = task.get_batch_iterator(
        dataset=dataset,
        max_tokens=max_tokens,
        max_sentences=None,
        max_positions=utils.resolve_max_positions(
            task.max_positions(),
            model.max_positions(),
        ),
        ignore_invalid_inputs=True,
        num_workers=1,
        shuffle=False,
    ).next_epoch_itr(shuffle=False)

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for sample in itr:
            if torch.cuda.is_available():
                sample = utils.move_to_cuda(sample)

            # 模型前向
            net_output = model(**sample["net_input"])

            # 获取对数概率
            lprobs = model.get_normalized_probs(net_output, log_probs=True)

            # 预测类别
            preds = torch.argmax(lprobs, dim=-1).cpu()

            # 真实标签，注意你任务中 target 是二维，取第0列
            targets = sample["target"][:, 0].cpu()

            all_preds.append(preds)
            all_targets.append(targets)

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    return all_preds, all_targets

def compute_accuracy(preds, targets):
    correct = (preds == targets).sum().item()
    total = targets.size(0)
    return correct / total if total > 0 else 0.0

@dataclass
class InferConfig(FairseqDataclass):
    task: Any = None
    decoding: DecodingConfig = DecodingConfig()
    common: CommonConfig = CommonConfig()
    common_eval: CommonEvalConfig = CommonEvalConfig()
    checkpoint: CheckpointConfig = CheckpointConfig()
    distributed_training: DistributedTrainingConfig = DistributedTrainingConfig()
    dataset: DatasetConfig = DatasetConfig()
    is_ax: bool = field(
        default=False,
        metadata={
            "help": "if true, assumes we are using ax for tuning and returns a tuple for ax to consume"
        },
    )

if __name__ == "__main__":
    import hydra
    from omegaconf import OmegaConf

    @hydra.main(config_path="conf", config_name="infer")
    def main(cfg):
        cfg=OmegaConf.load(os.getenv("WORK_DIR")+"/examples/hubert/config/classification/config.yaml")
        checkpoint_path = "/root/lanyun-tmp/PB-DSR/outputs/2025-08-04/00-53-53/checkpoints/checkpoint_last.pt"  # 替换成你的 checkpoint 路径

        container = OmegaConf.to_container(cfg, resolve=True, enum_to_str=True)
        #----wsy add----------------------------------------------------------------------------------
        container["common"]["user_dir"]=os.getenv("WORK_DIR")+"/examples/hubert"

        cfg = OmegaConf.create(container)
        OmegaConf.set_struct(cfg, True)

        utils.import_user_module(cfg.common)
        
        print("Loading task and model...")
        task, model = load_task_and_model(cfg, checkpoint_path)

        print("Running inference on test set...")
        preds, targets = inference(task, model)

        accuracy = compute_accuracy(preds, targets)
        print(f"Test accuracy: {accuracy:.4f}")

    main()
