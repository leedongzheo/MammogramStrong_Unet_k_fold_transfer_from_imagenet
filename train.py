import argparse
from dataset import*

def get_args():
    # Tham số bắt buộc nhập
    parser = argparse.ArgumentParser(description="Train, Pretrain hoặc Evaluate một model AI")
    parser.add_argument("--epoch", type=int, help="Số epoch để train")
    # parser.add_argument("--model", type=str, required=True, help="Đường dẫn đến model")
    parser.add_argument("--mode", type=str, choices=["train", "pretrain", "evaluate"], required=True, help="Chế độ: train hoặc pretrain hoặc evaluate")
    parser.add_argument("--data", type=str, required=True, help="Đường dẫn đến dataset đã giải nén")
    # Tham số trường hợp
    parser.add_argument("--checkpoint", type=str, help="Đường dẫn đến file checkpoint (chỉ dùng cho chế độ pretrain)")
    parser.add_argument("--augment", action='store_true', help="Bật Augmentation cho dữ liệu đầu vào")
    # Tham số mặc định(default)
    parser.add_argument("--saveas", type=str, help="Thư mục lưu checkpoint")
    parser.add_argument("--lr0", type=float, help="learning rate, default = 0.0001")
    parser.add_argument("--batchsize", type=int, help="Batch size, default = 8")

    parser.add_argument("--weight_decay", type=float,  help="weight_decay, default = 1e-6")
    parser.add_argument("--img_size", type=int, nargs=2,  help="Height and width of the image, default = [256, 256]")
    parser.add_argument("--numclass", type=int, help="shape of class, default = 1")
    parser.add_argument("--warmup", type=int, default=10, help="Số epoch để warm-up (augment nhẹ)")
    """
    # Với img_size, cách chạy: python script.py --img_size 256 256
    Nếu muốn nhập list dài hơn 3 phần tử, gõ 
    parser.add_argument("--img_size", type=int, nargs='+', default=[256, 256], help="Image dimensions")
    Chạy:
    python script.py --img_size 128 128 3
    """
    parser.add_argument("--loss", type=str, choices=["Dice_loss", "Hybric_loss", "BCEDice_loss", "BCEwDice_loss", "BCEw_loss", "SoftDice_loss", "Combo_loss", "Tversky_loss", "FocalTversky_loss" ], default="Combo_loss", help="Hàm loss sử dụng, default = Combo_loss")
    parser.add_argument("--optimizer", type=str, choices=["Adam", "SGD", "AdamW"], default="AdamW", help="Optimizer sử dụng, default = AdamW")
    args = parser.parse_args()
    
    # Kiểm tra logic tham số
    if args.mode in ["pretrain", "evaluate"] and not args.checkpoint:
        parser.error(f"--checkpoint là bắt buộc khi mode là '{args.mode}'")
        
    return args
def set_seed():
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
# --- [THÊM HÀM NÀY] HÀM HỖ TRỢ ĐÓNG/MỞ BĂNG ---
def set_grad_status(model, freeze=True):
    """
    Hàm đóng băng hoặc mở băng Backbone/Encoder.
    Hỗ trợ cả Model Custom (self.backbone) và Model SMP (self.encoder).
    """
    target_module = None
    
    # 1. Kiểm tra nếu là Model Custom (PyramidCbamGateResNetUNet)
    if hasattr(model, 'backbone'):
        target_module = model.backbone
        name = "Backbone (ResNet)"
    # 2. Kiểm tra nếu là Model SMP (DeepLabV3+, Unet++, ...)
    elif hasattr(model, 'encoder'):
        target_module = model.encoder
        name = "Encoder (SMP)"
    
    if target_module:
        for param in target_module.parameters():
            param.requires_grad = not freeze # Freeze = True -> requires_grad = False
        
        status = "FROZEN ❄️" if freeze else "UNFROZEN 🔥"
        print(f"[INFO] {name} is now {status}")
    else:
        print("[WARNING] Could not find 'backbone' or 'encoder' to freeze!")
# --- GLOBAL HELPER FUNCTION (FACTORY) ---
def model_factory(in_channels=3, num_classes=1):
    # model = smp.UnetPlusPlus(
    #     encoder_name="tu-resnest50d", 
    #     encoder_weights=None, # QUAN TRỌNG: Để None cho load nhanh, vì đằng nào cũng load checkpoint đè lên
    #     in_channels=in_channels,
    #     classes=num_classes,
    #     drop_path_rate=0.5
    # )
    model = smp.UnetPlusPlus(
        encoder_name="tu-resnest50d", 
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        
        # --- QUAN TRỌNG: THÊM DÒNG NÀY ĐỂ CÓ ATTENTION ---
        # scse giúp mô hình vừa lọc không gian (Spatial) vừa lọc kênh (Channel)
        decoder_attention_type="scse",
        
        # --- SỬA LỖI DROP_PATH_RATE ---
        # Đưa vào encoder_params mới đúng cú pháp
        drop_path_rate=0.5
)
    return model
def initialize_training_setup(args):
    from utils import get_loss_instance, _focal_tversky_global
    import optimizer as optimizer_module
    """
    Hàm khởi tạo dùng chung cho cả Train và Pretrain để tránh lặp code.
    Trả về: trainer, model, optimizer, criterion, scheduler
    """
    print(f"[INIT] Initializing Model, Optimizer, and Trainer...")
    
    # 1. Khởi tạo Model
    model = model_factory(in_channels=3, num_classes=1)

    # 2. Optimizer & Scheduler
    opt = optimizer_module.optimizer(model=model) 
    # 3. Khởi tạo Scheduler (Sequential: Warmup + Cosine)
    warmup_epochs = args.warmup if args.warmup > 0 else 10
    scheduler_warmup = LinearLR(
        opt, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
    )
    scheduler_cosine = CosineAnnealingWarmRestarts(
        opt, T_0=10, T_mult=2, eta_min=1e-6
    )
    scheduler = SequentialLR(
        opt, 
        schedulers=[scheduler_warmup, scheduler_cosine], 
        milestones=[warmup_epochs] 
    )

    # 4. Loss Function
    criterion = get_loss_instance(args.loss)
    # Cập nhật tham số nếu là FocalTversky
    # if args.loss == "FocalTversky_loss":
    #     alpha, beta, gamma = 0.4, 0.6, 1.33
    #     _focal_tversky_global.update_params(alpha=alpha, beta=beta, gamma=gamma)
    #     print(f"[CONFIG] Loss params updated: Alpha={alpha}, Beta={beta}, Gamma={gamma}")

    # 5. Trainer
    return model, opt, criterion, scheduler

def main(args):  
    print(f"\n[DEBUG TRAIN] args.loss bạn nhập từ bàn phím = {args.loss}")
    print("-" * 50)
    print(f"[INFO] Mode: {args.mode.upper()}")
    print("-" * 50)
    import numpy as np    
    import glob
    from trainer import Trainer
    from model import Unet, unet_pyramid_cbam_gate, Swin_unet
    # from model import Swin_unet
    import optimizer as optimizer_module
    from dataset import get_dataloaders
    from result import export, export_evaluate
    global trainer
    from utils import get_loss_instance, _focal_tversky_global
    from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
    import shutil
    # from utils import loss_func
    from torch.optim.lr_scheduler import _LRScheduler
    print("-" * 50)
    print(f"[INFO] Mode: {args.mode.upper()}")
    print("-" * 50)

    set_seed()
    if not os.path.exists(BASE_OUTPUT):
        os.makedirs(BASE_OUTPUT)
    # ==========================================================================
    # CHẾ ĐỘ TRAINING (4-FOLD CROSS VALIDATION)
    # ==========================================================================
    if args.mode == "train":
        fold_scores = [] # Lưu kết quả Dice của từng fold
        NUM_FOLDS = 4
        # --- VÒNG LẶP 4 FOLD ---
        for fold_idx in range(NUM_FOLDS):
            print("\n" + "#"*60)
            print(f"### STARTING FOLD {fold_idx} / {NUM_FOLDS-1} ###")
            print("#"*60 + "\n")
            
            # 1. Khởi tạo lại mọi thứ cho Fold mới
            model, opt, criterion, scheduler = initialize_training_setup(args)
            # 1. Khởi tạo Model
            print(f"[INFO] Initializing Model...")
            # 4. Khởi tạo Trainer
            # Lưu ý: Trainer lưu reference tới criterion_init. 
            # Nếu criterion_init là _focal_tversky_loss, mọi thay đổi trên _focal_tversky_loss sẽ tự động cập nhật trong Trainer.
            # Reset trạng thái
            trainer = Trainer(model=model, optimizer=opt, criterion=criterion, scheduler=scheduler, patience=10, device=DEVICE)
            trainer.best_val_loss = float('inf')
            resume_checkpoint = None
            # --- SETUP AUGMENTATION ---      
            if args.augment:
                mode_stage1 = 'weak'
                mode_stage23 = 'strong'
                print(f"[INFO] Augmentation: ON (Stage 1: {mode_stage1} -> Stage 2/3: {mode_stage23})")
            else:
                mode_stage1 = 'none'
                mode_stage23 = 'none'
                print(f"[INFO] Augmentation: OFF (All Stages: none)")
            
            # =========================================================
            # GIAI ĐOẠN 1: WARM-UP
            # =========================================================
            if args.augment and args.warmup > 0:
                print("\n" + "="*40)
                print(f"\n[FOLD {fold_idx}] STAGE 1: WARM-UP (Freeze Backbone) (10 Epochs)")
                print(f" Config: Light Augment | Loss: {args.loss}")
                print("="*40)

                trainLoader_weak, validLoader, _ = get_dataloaders(aug_mode=mode_stage1,state='train', fold_idx=fold_idx)
            
                # Đảm bảo params đúng cho GD1 (nếu dùng Focal)
                if args.loss == "FocalTversky_loss":
                    _focal_tversky_global.update_params(alpha=0.7, beta=0.3, gamma=1.33)
                # --- [THÊM] ĐÓNG BĂNG BACKBONE ---
                set_grad_status(model, freeze=True)
                trainer.num_epochs = args.warmup
                trainer.patience = 999      
                trainer.train(trainLoader_weak, validLoader, resume_path=None)
                # --- [THÊM] MỞ BĂNG BACKBONE (Để chuẩn bị cho GD2) ---
                set_grad_status(model, freeze=False)
                resume_checkpoint = "best_dice_mass_model.pth" 
            else:
                print(f"\n[FOLD {fold_idx}] Skipping Stage 1 (Warm-up). Unfreezing directly. Starting directly with Main Training.")
                # Đảm bảo chắc chắn là đã Unfreeze nếu không chạy Stage 1
                set_grad_status(model, freeze=False)
                resume_checkpoint = None
            # =========================================================
            # GIAI ĐOẠN 2: INTERMEDIATE TUNING (Chỉ FocalTversky)
            # =========================================================
            if args.loss == "FocalTversky_loss":
                print("\n" + "="*40)
                print(f"\n[FOLD {fold_idx}] STAGE 2: INTERMEDIATE TUNING (Full Finetune)")
                print(" Config: Heavy Augment | Alpha=0.7")
                print("="*40)
                # Đảm bảo backbone đã được mở khóa (double check)
                set_grad_status(model, freeze=False)
                trainLoader_strong, validLoader, _ = get_dataloaders(aug_mode=mode_stage23, state='train', fold_idx=fold_idx)
            
                # Update Params (Thực tế GD2 vẫn dùng 0.7, nhưng gọi lại cho chắc chắn hoặc nếu bạn muốn chỉnh khác)
                # KHÔNG CẦN gán trainer.criterion = ... vì nó đã trỏ cùng 1 vùng nhớ
                _focal_tversky_global.update_params(alpha=0.7, beta=0.3, gamma=1.33)
            
                trainer.num_epochs = 150 
                trainer.patience = 10   
                trainer.early_stop_counter = 0
            
                trainer.train(trainLoader_strong, validLoader, resume_path=resume_checkpoint)
                resume_checkpoint = "best_dice_mass_model.pth"
                print(f"[TRANSITION] Stage 2 Finished. Best model '{resume_checkpoint}' will be loaded for Stage 3.")
                if os.path.exists(resume_checkpoint):
                    backup_name = "stage2_final_best.pth" # Tên file backup
                    shutil.copy(resume_checkpoint, backup_name)
                    print(f"[BACKUP] Safe copy created: {resume_checkpoint} -> {backup_name}")
            # ----------------------------------------
            else:
                print(f"\n[FOLD {fold_idx}] Skipping Stage 2 (Only for FocalTversky).")

            # =========================================================
            # GIAI ĐOẠN 3: FINAL TRAINING
            # =========================================================
            print("\n" + "="*40)
            print(f"\n[FOLD {fold_idx}] STAGE 3: FINAL TRAINING")
            # [BƯỚC 1: QUAN TRỌNG] Load Checkpoint thủ công TRƯỚC KHI chỉnh sửa bất cứ thứ gì
            if resume_checkpoint and os.path.exists(resume_checkpoint):
                print(f"[INFO] Manually loading checkpoint for Stage 3 setup: {resume_checkpoint}")
                trainer.load_checkpoint(resume_checkpoint)
            else:
                print("[WARNING] No checkpoint found for Stage 3! Training from scratch?")
            
            set_grad_status(model, freeze=False)
            if args.loss == "FocalTversky_loss":
            # >> CHIẾN LƯỢC 3 GIAI ĐOẠN (Focal) <<
                print(" Config: Heavy Augment | Alpha=0.4 (Reduce FP) | LR REDUCED Strategy: Start Low (1e-5) -> Restart High (1e-4)")
            
                # 1. Update params "nóng"
                _focal_tversky_global.update_params(alpha=0.4, beta=0.6, gamma=1.33)
            
                # 2. Reset Best Loss (Vì scale loss thay đổi)
                trainer.best_val_loss = float('inf')
                # 3. Giảm LR
                # current_lr = trainer.optimizer.param_groups[0]['lr']
                # new_lr = current_lr * 0.1
                new_lr = 1e-5
                for param_group in trainer.optimizer.param_groups:
                    param_group['lr'] = new_lr
                print(f"[SWITCH] Switching logic from SequentialLR -> ReduceLROnPlateau for Final Stage with LR forced to {new_lr}")
            
                # 4. KHỞI TẠO LẠI SCHEDULER (Hack thời gian)

                trainer.scheduler = ReduceLROnPlateau(
                    trainer.optimizer, 
                    mode='max',      # Theo dõi Dice Mass (càng cao càng tốt)
                    factor=0.5,      # Giảm 1 nửa khi bão hòa
                    patience=5,     # Chờ 10 epoch
                    # verbose=True,
                    min_lr=1e-6      # Đáy để kích hoạt reset
                )
                print(f"[CONFIG] Scheduler Reset! Mode: Arithmetic (10 -> 20 -> 30...)")            
            else:
                # >> CHIẾN LƯỢC 2 GIAI ĐOẠN (Loss khác) <<
                print(f" Config: Heavy Augment | Loss: {args.loss} | KEEP LR")
                # Không giảm LR, Không đổi params
                # Trainer vẫn giữ nguyên criterion khởi tạo từ đầu

            print("="*40)

            # Load Data Strong (Dùng chung cho cả 2 nhánh)
            trainLoader_strong, validLoader, _ = get_dataloaders(aug_mode=mode_stage23,state='train', fold_idx=fold_idx)
        
            trainer.num_epochs = NUM_EPOCHS # Max epoch
            trainer.patience = 25  # Patient 20 cho GD3         
            trainer.early_stop_counter = 0
            # Chạy GD3 đến khi Early Stop kích hoạt        
            trainer.train(trainLoader_strong, validLoader, resume_path=None) 
            # LƯU KẾT QUẢ CỦA FOLD NÀY
            best_dice = trainer.best_dice_mass
            print(f"--> [RESULT] Fold {fold_idx} Best Dice: {best_dice:.4f}")
            fold_scores.append(best_dice)
            print(f"\n[INFO] Exporting for FOLD {fold_idx} Training Results (Stage 1-3)...")
            export(trainer, fold_idx=fold_idx)
            # =========================================================
            # GIAI ĐOẠN 4: SWA (STOCHASTIC WEIGHT AVERAGING)
            # =========================================================
            # Chỉ chạy SWA nếu đang dùng FocalTversky (chiến lược của bạn)
            if args.loss == "FocalTversky_loss":
                print("\n" + "="*40)
                print(f"\n[FOLD {fold_idx}] STAGE 4:: SWA FINETUNING (The Secret Weapon)")
                print(" Strategy: Constant LR | No Early Stop | 20 Epochs")
                print("="*40)
                # 1. Xác định thư mục fold vừa export để tìm best model
                fold_dir = os.path.join(BASE_OUTPUT, f"fold_{fold_idx}")
                os.makedirs(fold_dir, exist_ok=True) # Đảm bảo có folder
                # 1. QUAN TRỌNG: Load lại BEST MODEL của GD3 (Không dùng model cuối cùng)
                path_to_best_model = os.path.join(fold_dir, "best_dice_mass_model.pth")
                if not os.path.exists(path_to_best_model):
                    best_ep = trainer.best_epoch_dice
                    best_d = trainer.best_dice_mass
                    folder_name = f"output_epoch{best_ep}_diceMass{best_d:.4f}"
                    path_to_best_model = os.path.join(BASE_OUTPUT, folder_name, "best_dice_mass_model.pth")

                if os.path.exists(path_to_best_model):
                    print(f"[INFO] Loading BEST model from previous stage for SWA: {path_to_best_model}")
                    trainer.load_checkpoint(path_to_best_model)
                else:
                    print(f"[WARNING] Could not find {path_to_best_model}. Using current weights.")
                # 2. Khởi tạo SWA
                swa_model = AveragedModel(trainer.model)
                # LR cho SWA: Cao hơn GD3 một chút để thoát hố (5e-5 là an toàn với AdamW)
                swa_lr = 5e-5 
                swa_scheduler = SWALR(trainer.optimizer, swa_lr=swa_lr, anneal_epochs=3)
            
                print(f"[CONFIG] SWA Scheduler set. LR: {swa_lr}")

                # 3. Cấu hình vòng lặp SWA
                SWA_EPOCHS = 5 # Chạy cố định
                trainer.patience = 999 # Tắt Early Stop
                trainer.early_stop_counter = 0
            
                # Chúng ta sẽ dùng lại hàm train() của Trainer nhưng chạy từng epoch một
                # để chèn logic update_parameters vào giữa.
            
                print("[INFO] Starting SWA Loop...")
                for epoch in range(SWA_EPOCHS):
                    # Hack: Set epoch = 1 để Trainer chạy 1 vòng rồi thoát ra
                    trainer.num_epochs = 1 
                    trainer.start_epoch = 0 
                    # Gán scheduler SWA vào trainer
                    trainer.scheduler = swa_scheduler
                    
                    # Train 1 epoch (Không load checkpoint, chạy tiếp từ bộ nhớ)
                    # Lưu ý: Trainer sẽ in ra log validation, cứ kệ nó.
                    print(f"\n[SWA Fold {fold_idx}] Epoch {epoch+1}/{SWA_EPOCHS}")
                    trainer.train(trainLoader_strong, validLoader, resume_path=None)
                    
                    # Cập nhật trọng số trung bình
                    swa_model.update_parameters(trainer.model)
                    
                    # Step Scheduler
                    swa_scheduler.step()
                
                # 4. Cập nhật Batch Norm (Bước bắt buộc)
                print("\n[INFO] Updating Batch Normalization statistics for SWA Model...")
                update_bn(trainLoader_strong, swa_model, device=DEVICE)

                # 5. Lưu và Đánh giá SWA Model
                swa_save_path = os.path.join(fold_dir, "best_model_swa.pth")
                print(f"[INFO] Saving SWA Model to {swa_save_path}")
                swa_checkpoint = {
                    'epoch': SWA_EPOCHS,
                    'model_state_dict': swa_model.state_dict(),         # <--- Đã sửa để khớp tên layer
                    'optimizer_state_dict': trainer.optimizer.state_dict(), # Để không lỗi optimizer
                    
                    # Các chỉ số thống kê (Lấy từ trainer hiện tại để lưu làm kỷ niệm)
                    # 'best_val_loss': trainer.best_val_loss, 
                    'best_dice_mass': trainer.best_dice_mass,
                    # 'best_iou_mass': trainer.best_iou_mass,
                    # 'history': trainer.history,
                    
                    # QUAN TRỌNG: KHÔNG ĐƯỢC THÊM 'scheduler_state_dict' VÀO ĐÂY
                    # Nếu thêm 'scheduler_state_dict': None -> Sẽ bị lỗi NoneType crash ngay.
                }
                torch.save(swa_checkpoint, swa_save_path)
                # export(trainer)
                # 4. Evaluate SWA
                print("\n[INFO] Evaluating SWA Model...")
                # Gán model SWA vào trainer để evaluate
                trainer.model = swa_model
            
                visual_folder = os.path.join(fold_dir, "prediction_images_swa")
                os.makedirs(visual_folder, exist_ok=True)
            
                trainer.evaluate(
                    test_loader=validLoader, 
                    checkpoint_path=swa_save_path,
                    save_visuals=True,          
                    output_dir=visual_folder    
                )
                export_evaluate(trainer, split_name="valid_swa", fold_idx=fold_idx)
        # --- TỔNG KẾT SAU 4 FOLD ---
        if fold_scores:
            mean_score = np.mean(fold_scores)
            std_score = np.std(fold_scores)
            print("\n" + "="*60)
            print(f" FINAL 4-FOLD CV RESULTS")
            print(f" Scores per fold: {fold_scores}")
            print(f" Average Dice: {mean_score:.4f} (+/- {std_score:.4f})")
            print("="*60)   
    # ==========================================================================
    # CHẾ ĐỘ PRETRAIN (Chạy 1 lần, không chia fold)
    # ========================================================================== 
    # (Giữ nguyên phần pretrain/evaluate)
    elif args.mode == "pretrain":
        print(f"\n[INFO] Mode: PRETRAIN (Single Run - No CV)")
        model, opt, criterion, scheduler = initialize_training_setup(args)
        trainer = Trainer(model=model, optimizer=opt, criterion=criterion, scheduler=scheduler, patience=20, device=DEVICE)
        aug_type = 'strong' if args.augment else 'none'
        # Pretrain dùng toàn bộ trainset, không cần fold_idx
        trainLoader, validLoader, _ = get_dataloaders(aug_mode=aug_type, state='train', fold_idx=None) 
        # trainer.patience = 20
        trainer.train(trainLoader, validLoader, resume_path=args.checkpoint)
        export(trainer, fold_idx=None)
    # ==========================================================================
    # CHẾ ĐỘ EVALUATE (ENSEMBLE)
    # ==========================================================================
    elif args.mode == "evaluate":
        print(f"[INFO] Mode: ENSEMBLE EVALUATION on TEST SET")
        # 1. Load Data Test (Riêng biệt)
        _, _, testLoader = get_dataloaders(aug_mode='none', state='evaluate', fold_idx=0) # Fold idx để lấy stats, không ảnh hưởng data
        # 2. Tìm Model Paths
        model_paths = []
        base_checkpoint_path = args.checkpoint 
        NUM_FOLDS_TO_EVAL = 4 
        print(f"[SEARCH] Looking for models in: {base_checkpoint_path}")
        for i in range(NUM_FOLDS_TO_EVAL):
            # Tìm file .pth trong mỗi fold
            search_pattern = os.path.join(base_checkpoint_path, f"fold_{i}", "**", "best_dice_mass_model.pth")
            files = glob.glob(search_pattern, recursive=True)
            if files:
                model_paths.append(files[0])
                print(f"  + Fold {i}: Found {os.path.basename(files[0])}")
            else:
                print(f"  ! Fold {i}: Warning - File not found at {search_pattern}")
        if len(model_paths) == 0:
            raise ValueError("Không tìm thấy model nào! Kiểm tra lại đường dẫn output.")
        # 3. Khởi tạo Ensemble
        print(f"[ENSEMBLE] Initializing Ensemble with {len(model_paths)} models...")
        ensemble_model = EnsembleModel(
            model_class=model_factory,  # Dùng lại hàm factory ở đầu file
            checkpoint_paths=model_paths, 
            device=DEVICE,
            in_channels=3,
            num_classes=1
        )
        # 4. Trainer (Evaluate Only) - Truyền None cho các tham số train
        trainer = Trainer(
            model=ensemble_model, 
            device=DEVICE,
            optimizer=None, 
            criterion=None, 
            scheduler=None
        )
        ensemble_output_dir = os.path.join(base_checkpoint_path, "ensemble_predictions_final")
        os.makedirs(ensemble_output_dir, exist_ok=True)
        print(f"[EXEC] Running Inference & Visualization...")
        trainer.evaluate(
            test_loader=testLoader, 
            checkpoint_path=None, 
            save_visuals=True, 
            output_dir=ensemble_output_dir
        )
        export_evaluate(trainer, split_name="final_ensemble_test", fold_idx="ensemble")
        print("[DONE] Ensemble Evaluation Finished.")

if __name__ == "__main__":
    args = get_args()
    main(args)
