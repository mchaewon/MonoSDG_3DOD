# """
#     Script for launching training process
# """
# import os
# from easydict import EasyDict
# from fire import Fire
# import torch
# from torch.utils.data import DataLoader
# from torch.utils.tensorboard import SummaryWriter

# from _path_init import *
# from visualDet3D.networks.utils.registry import DETECTOR_DICT, DATASET_DICT, PIPELINE_DICT
# from visualDet3D.networks.utils.utils import get_num_parameters
# from visualDet3D.utils.timer import Timer
# from visualDet3D.utils.utils import LossLogger, cfg_from_file, set_random_seed
# from visualDet3D.networks.optimizers import optimizers, schedulers

# def main(config="config/config.py", experiment_name="default", world_size=1, local_rank=-1):
#     """Main function for the training script.

#     KeywordArgs:
#         config (str): Path to config file.
#         experiment_name (str): Custom name for the experitment, only used in tensorboard.
#         world_size (int): Number of total subprocesses in distributed training. 
#         local_rank: Rank of the process. Should not be manually assigned. 0-N for ranks in distributed training (only process 0 will print info and perform testing). -1 for single training. 
#     """

#     # Get configuration
#     cfg = cfg_from_file(config)
#     set_random_seed(cfg.trainer.random_seed if cfg.trainer.random_seed is not None else 444)
    
#     # Collect distributed (or not) information
#     cfg.dist = EasyDict()
#     cfg.dist.world_size = world_size
#     cfg.dist.local_rank = local_rank
#     is_distributed = local_rank >= 0  # local_rank < 0 -> single training
#     is_logging = local_rank <= 0  # only log and test with main process
#     is_evaluating = local_rank <= 0

#     # Setup writer if local_rank > 0
#     recorder_dir = os.path.join(cfg.path.log_path, experiment_name + f"config={config}")
#     if is_logging:
#         # Clean up the dir if it exists before
#         if os.path.isdir(recorder_dir):
#             os.system("rm -r {}".format(recorder_dir))
#             print("Cleaned up the recorder directory of {}".format(recorder_dir))
#         writer = SummaryWriter(recorder_dir)

#         # Record config object using pprint
#         import pprint
#         formatted_cfg = pprint.pformat(cfg)
#         writer.add_text("config.py", formatted_cfg.replace(' ', '&nbsp;').replace('\n', '  \n'))  # add space for markdown style in tensorboard text
#     else:
#         writer = None

#     # Set up GPU and distribution process
#     if is_distributed:
#         cfg.trainer.gpu = local_rank  # local_rank will overwrite the GPU in configure file
#     gpu = min(cfg.trainer.gpu, torch.cuda.device_count() - 1)
#     torch.backends.cudnn.benchmark = getattr(cfg.trainer, 'cudnn', False)
#     torch.cuda.set_device(gpu)
#     if is_distributed:
#         torch.distributed.init_process_group(backend='nccl', init_method='env://')
#     print(local_rank)
#     print(world_size)

#     # Define datasets and dataloader
#     dataset_train = DATASET_DICT[cfg.data.train_dataset](cfg)
#     dataset_val = DATASET_DICT[cfg.data.val_dataset](cfg, "validation")

#     dataloader_train = DataLoader(
#         dataset_train, num_workers=cfg.data.num_workers,
#         batch_size=cfg.data.batch_size, collate_fn=dataset_train.collate_fn, shuffle=local_rank < 0, drop_last=True,
#         sampler=torch.utils.data.DistributedSampler(dataset_train, num_replicas=world_size, rank=local_rank, shuffle=True) if local_rank >= 0 else None
#     )
#     dataloader_val = DataLoader(
#         dataset_val, num_workers=cfg.data.num_workers,
#         batch_size=cfg.data.batch_size, collate_fn=dataset_val.collate_fn, shuffle=False, drop_last=True
#     )

#     # Create the model
#     detector = DETECTOR_DICT[cfg.detector.name](cfg.detector)

#     # Load old model if needed
#     old_checkpoint = getattr(cfg.path, 'pretrained_checkpoint', None)
#     if old_checkpoint is not None:
#         state_dict = torch.load(old_checkpoint, map_location='cpu')
#         detector.load_state_dict(state_dict)

#     # Convert to cuda
#     if is_distributed:
#         detector = torch.nn.SyncBatchNorm.convert_sync_batchnorm(detector)
#         detector = torch.nn.parallel.DistributedDataParallel(detector.cuda(), device_ids=[gpu], output_device=gpu, find_unused_parameters=True)
#     else:
#         detector = detector.cuda()
#     detector.train()

#     # Record basic information of the model
#     if is_logging:
#         string1 = detector.__str__().replace(' ', '&nbsp;').replace('\n', '  \n')
#         writer.add_text("model structure", string1)  # add space for markdown style in tensorboard text
#         num_parameters = get_num_parameters(detector)
#         print(f'Number of trained parameters of the model: {num_parameters}')
    
#     # Define optimizer and weight decay
#     optimizer = optimizers.build_optimizer(cfg.optimizer, detector)

#     # Define scheduler
#     scheduler_config = getattr(cfg, 'scheduler', None)
#     scheduler = schedulers.build_scheduler(scheduler_config, optimizer)
#     is_iter_based = getattr(scheduler_config, "is_iter_based", False)

#     # Define loss logger
#     training_loss_logger = LossLogger(writer, 'train') if is_logging else None

#     # Training pipeline
#     if 'training_func' in cfg.trainer:
#         training_dection = PIPELINE_DICT[cfg.trainer.training_func]
#     else:
#         raise KeyError

#     # Get evaluation pipeline
#     if 'evaluate_func' in cfg.trainer:
#         evaluate_detection = PIPELINE_DICT[cfg.trainer.evaluate_func]
#         print("Found evaluate function {}".format(cfg.trainer.evaluate_func))
#     else:
#         evaluate_detection = None
#         print("Evaluate function not found")

#     # Timer is used to estimate ETA
#     timer = Timer()

#     print('Num training images: {}'.format(len(dataset_train)))

#     global_step = 0

#     for epoch_num in range(cfg.trainer.max_epochs):
#         # Start training for one epoch
#         detector.train()
#         if training_loss_logger:
#             training_loss_logger.reset()
#         for iter_num, data in enumerate(dataloader_train):
#             training_dection(data, detector, optimizer, writer, training_loss_logger, global_step, epoch_num, cfg)

#             global_step += 1

#             if is_iter_based:
#                 scheduler.step()

#             if is_logging and global_step % cfg.trainer.disp_iter == 0:
#                 # Log loss, print out and write to tensorboard in main process
#                 if 'total_loss' not in training_loss_logger.loss_stats:
#                     print(f"\nIn epoch {epoch_num}, iteration:{iter_num}, global_step:{global_step}, total_loss not found in logger.")
#                 else:
#                     log_str = 'Epoch: {} | Iteration: {}  | Running loss: {:1.5f} | eta:{} | proposed_loss: {:1.5f}'.format(
#                         epoch_num, iter_num, training_loss_logger.loss_stats['total_loss'].avg,
#                         timer.compute_eta(global_step, len(dataloader_train) * cfg.trainer.max_epochs), training_loss_logger.loss_stats['proposed_loss'].avg)
#                     print(log_str)
#                     writer.add_text("training_log/train", log_str, global_step)
#                     training_loss_logger.log(global_step)

#         if not is_iter_based:
#             scheduler.step()

#         # Save model in main process if needed
#         if is_logging:
#             checkpoint = {
#                 'epoch': epoch_num,
#                 'model_state_dict': detector.module.state_dict() if is_distributed else detector.state_dict(),
#                 'optimizer_state_dict': optimizer.state_dict(),
#                 'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None
#             }
#             torch.save(checkpoint, os.path.join(cfg.path.checkpoint_path, f'{cfg.detector.name}_latest.pth'))
#         if is_logging and (epoch_num + 1) % cfg.trainer.save_iter == 0:
#             torch.save(detector.module.state_dict() if is_distributed else detector.state_dict(), os.path.join(
#                 cfg.path.checkpoint_path, '{}_{}.pth'.format(cfg.detector.name, epoch_num)
#             ))

#         # Test model in main process if needed
#         if is_evaluating and evaluate_detection is not None and cfg.trainer.test_iter > 0 and (epoch_num + 1) % cfg.trainer.test_iter == 0:
#             print("\n/**** start testing after training epoch {} ******/".format(epoch_num))
#             evaluate_detection(cfg, detector.module if is_distributed else detector, dataset_val, writer, epoch_num)
#             print("/**** finish testing after training epoch {} ******/".format(epoch_num))

#         if is_distributed:
#             torch.distributed.barrier()  # wait until all finish an epoch

#         if is_logging:
#             writer.flush()

# if __name__ == '__main__':
#     Fire(main)


"""
    Script for launching training process (with Resume support)
"""
import os
from easydict import EasyDict
from fire import Fire
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from _path_init import *
from visualDet3D.networks.utils.registry import DETECTOR_DICT, DATASET_DICT, PIPELINE_DICT
from visualDet3D.networks.utils.utils import get_num_parameters
from visualDet3D.utils.timer import Timer
from visualDet3D.utils.utils import LossLogger, cfg_from_file, set_random_seed
from visualDet3D.networks.optimizers import optimizers, schedulers


def main(config="config/config.py", experiment_name="default", world_size=1, local_rank=-1):
    """Main function for the training script with resume support."""

    # === [0] Load config ===
    cfg = cfg_from_file(config)
    set_random_seed(cfg.trainer.random_seed if cfg.trainer.random_seed is not None else 444)

    cfg.dist = EasyDict()
    cfg.dist.world_size = world_size
    cfg.dist.local_rank = local_rank
    is_distributed = local_rank >= 0
    is_logging = local_rank <= 0
    is_evaluating = local_rank <= 0

    recorder_dir = os.path.join(cfg.path.log_path, experiment_name + f"config={config}")
    if is_logging:
        if os.path.isdir(recorder_dir):
            os.system(f"rm -r {recorder_dir}")
            print(f"Cleaned up the recorder directory of {recorder_dir}")
        writer = SummaryWriter(recorder_dir)

        import pprint
        formatted_cfg = pprint.pformat(cfg)
        writer.add_text("config.py", formatted_cfg.replace(' ', '&nbsp;').replace('\n', '  \n'))
    else:
        writer = None

    # === [1] GPU / Distributed setup ===
    if is_distributed:
        cfg.trainer.gpu = local_rank
    gpu = min(cfg.trainer.gpu, torch.cuda.device_count() - 1)
    torch.backends.cudnn.benchmark = getattr(cfg.trainer, 'cudnn', False)
    torch.cuda.set_device(gpu)
    if is_distributed:
        torch.distributed.init_process_group(backend='nccl', init_method='env://')

    # === [2] Datasets ===
    dataset_train = DATASET_DICT[cfg.data.train_dataset](cfg)
    dataset_val = DATASET_DICT[cfg.data.val_dataset](cfg, "validation")

    dataloader_train = DataLoader(
        dataset_train,
        num_workers=cfg.data.num_workers,
        batch_size=cfg.data.batch_size,
        collate_fn=dataset_train.collate_fn,
        shuffle=local_rank < 0,
        drop_last=True,
        sampler=torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=world_size, rank=local_rank, shuffle=True
        ) if is_distributed else None
    )
    dataloader_val = DataLoader(
        dataset_val,
        num_workers=cfg.data.num_workers,
        batch_size=cfg.data.batch_size,
        collate_fn=dataset_val.collate_fn,
        shuffle=False,
        drop_last=True
    )

    # === [3] Model ===
    detector = DETECTOR_DICT[cfg.detector.name](cfg.detector)
    detector = detector.cuda()

    # === [4] Optimizer / Scheduler ===
    optimizer = optimizers.build_optimizer(cfg.optimizer, detector)
    scheduler_config = getattr(cfg, 'scheduler', None)
    scheduler = schedulers.build_scheduler(scheduler_config, optimizer)
    is_iter_based = getattr(scheduler_config, "is_iter_based", False)

    # === [5] Resume checkpoint ===
    start_epoch = 0
    resume_checkpoint = getattr(cfg.path, 'resume_checkpoint', None)

    if resume_checkpoint is not None and os.path.exists(resume_checkpoint):
        print(f"[Resume] Loading checkpoint from: {resume_checkpoint}")
        checkpoint = torch.load(resume_checkpoint, map_location='cpu')

        if 'model_state_dict' in checkpoint:
            detector.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict'] is not None:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint.get('epoch', 0) + 1
            print(f"[Resume] Resuming training from epoch {start_epoch}")
        else:
            detector.load_state_dict(checkpoint)
            print("[Resume] Loaded model weights only (no optimizer/scheduler). Starting from epoch 0.")
    else:
        print("[Resume] No checkpoint found. Starting from scratch.")

    # === [6] Distributed wrapper ===
    if is_distributed:
        detector = torch.nn.SyncBatchNorm.convert_sync_batchnorm(detector)
        detector = torch.nn.parallel.DistributedDataParallel(
            detector.cuda(), device_ids=[gpu], output_device=gpu, find_unused_parameters=True
        )

    # === [7] Logging ===
    if is_logging:
        string1 = detector.__str__().replace(' ', '&nbsp;').replace('\n', '  \n')
        writer.add_text("model structure", string1)
        print(f'Number of trained parameters: {get_num_parameters(detector)}')

    # === [8] Training utilities ===
    training_loss_logger = LossLogger(writer, 'train') if is_logging else None
    training_dection = PIPELINE_DICT[cfg.trainer.training_func]
    evaluate_detection = PIPELINE_DICT[cfg.trainer.evaluate_func] if 'evaluate_func' in cfg.trainer else None
    timer = Timer()
    print(f'Num training images: {len(dataset_train)}')

    # === [9] Training loop ===
    global_step = 0
    best_metric = -1e9
    best_epoch = -1  # [fix] 첫 평가에서 metric이 None이면 아래 print에서 NameError

    if start_epoch >= cfg.trainer.max_epochs:
        # [fix] 다 끝난 run의 *_latest.pth가 resume되면 학습 없이 조용히 종료되던 문제를 알림
        print(f"[Warn] resume checkpoint epoch ({start_epoch}) >= max_epochs ({cfg.trainer.max_epochs}): nothing to train. "
              f"Remove/rename {resume_checkpoint} to start a new run.")

    for epoch_num in range(start_epoch, cfg.trainer.max_epochs):
        detector.train()
        if training_loss_logger:
            training_loss_logger.reset()

        for iter_num, data in enumerate(dataloader_train):
            training_dection(data, detector, optimizer, writer, training_loss_logger, global_step, epoch_num, cfg)
            global_step += 1

            if is_iter_based:
                scheduler.step()

            if is_logging and global_step % cfg.trainer.disp_iter == 0:
                if 'total_loss' not in training_loss_logger.loss_stats:
                    print(f"[Warn] Epoch {epoch_num} Iter {iter_num} — total_loss not found.")
                else:
                    log_str = (
                        f"Epoch: {epoch_num} | Iter: {iter_num} | "
                        f"Loss: {training_loss_logger.loss_stats['total_loss'].avg:.5f} | "
                        f"ETA: {timer.compute_eta(global_step, len(dataloader_train)*cfg.trainer.max_epochs)} | "
                        f"Proposed: {training_loss_logger.loss_stats['proposed_loss'].avg:.5f}"
                    )
                    print(log_str)
                    writer.add_text("training_log/train", log_str, global_step)
                    training_loss_logger.log(global_step)

        if not is_iter_based:
            scheduler.step()

        # === [10] Save checkpoint (with optimizer/scheduler) ===
        if is_logging:
            # os.makedirs(cfg.path.checkpoint_path, exist_ok=True)
            checkpoint = {
                'epoch': epoch_num,
                'model_state_dict': detector.module.state_dict() if is_distributed else detector.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None
            }
            torch.save(checkpoint, os.path.join(cfg.path.checkpoint_path, f"{cfg.detector.name}_latest.pth"))

        # Save periodic checkpoints
        if is_logging and (epoch_num + 1) % cfg.trainer.save_iter == 0:
            torch.save(checkpoint, os.path.join(cfg.path.checkpoint_path, f"{cfg.detector.name}_{epoch_num}.pth"))

        # === [11] Evaluation ===
        if is_evaluating and evaluate_detection is not None and cfg.trainer.test_iter > 0 and (epoch_num + 1) % cfg.trainer.test_iter == 0:
            print(f"\n/**** start testing after training epoch {epoch_num} ******/")
            val_metric = evaluate_detection(cfg, detector.module if is_distributed else detector, dataset_val, writer, epoch_num)
            print(f"/**** finish testing after training epoch {epoch_num} ******/\n")

            # ✅ [NEW] Best model tracking
            if val_metric is not None and val_metric > best_metric:
                best_metric = val_metric
                best_epoch = epoch_num

                best_path = os.path.join(cfg.path.checkpoint_path, f"{cfg.detector.name}_best.pth")
                torch.save({
                    'epoch': epoch_num,
                    'val_metric': best_metric,
                    'model_state_dict': detector.module.state_dict() if is_distributed else detector.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None
                }, best_path)
                print(f"✅ [BEST MODEL UPDATED] Epoch {epoch_num} | val_metric={best_metric:.4f}")
            elif val_metric is None:
                print(f"[Warn] Epoch {epoch_num}: validation metric could not be parsed (best={best_metric:.4f} @ {best_epoch})")
            else:
                print(f"Epoch {epoch_num}: val_metric={val_metric:.4f} (best={best_metric:.4f} @ {best_epoch})")

        if is_distributed:
            torch.distributed.barrier()

        if is_logging:
            writer.flush()
    
    # # ==============================
    # # 1) Cosine similarity plot
    # # ==============================
    # sd = detector.module.mono_core.self_distill if is_distributed else detector.mono_core.self_distill
    # if is_logging:
    #     from tools.visualize_cosine import plot_cosine_log
    #     plot_cosine_log(sd)
    #     print("[Distill] Cosine similarity plot saved.")
    # # ==============================
    # # 2) TSNE visualization
    # # ==============================
    # if is_logging:
    #     from tools.visualize_tsne import visualize_tsne
    #     visualize_tsne(sd, save_path="distill_tsne.png")
    #     print("[Distill] TSNE visualization saved.")

if __name__ == '__main__':
    Fire(main)

