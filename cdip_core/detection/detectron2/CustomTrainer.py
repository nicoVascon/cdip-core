import json
import sys
import os
import distutils.core
import logging
import torch
import time

from cdip_core import paths as cdip_paths

# try:
#     import detectron2
#     print("Detectron2 successfully imported.")
# except ModuleNotFoundError:    
#     current_dir = os.path.dirname(os.path.abspath(__file__))
#     from cdip_core import paths
#     detectron2_dir = paths.DETECTRON2_DIR
#     distutils.core.run_setup(detectron2_dir + "/detectron2/setup.py")
#     sys.path.insert(0, detectron2_dir + '/detectron2')
#     import detectron2
#     print("Detectron2 successfully imported after run_setup().")
import detectron2  # cdip-detectron2 must be installed
    
from detectron2.utils.logger import setup_logger
setup_logger()

# import some common libraries
import numpy as np
import os, json, cv2, random
from matplotlib import pyplot as plt

# import some common detectron2 utilities
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator
from detectron2.utils.events import EventStorage
from cdip_core.detection.detectron2.LossEvalHook import LossEvalHook
from detectron2.data import DatasetMapper, build_detection_test_loader
from detectron2.engine.hooks import BestCheckpointer
import detectron2.utils.comm as comm
from detectron2.data.dataset_mapper import DatasetMapper_LatentRep
from detectron2.evaluation import verify_results
from detectron2.engine.defaults import default_writers

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.utils.visualizer import Visualizer

from cdip_core.utils import Generic_Functions as gf

import copy

np.float = float

class CustomTrainer(DefaultTrainer):
    """
    Custom Trainer deriving from the "DefaultTrainer"
    Overloads build_hooks to add a hook to calculate loss on the test set during training.
    """
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        return COCOEvaluator(dataset_name, cfg, True, output_folder)
                    
    def build_hooks(self):
        hooks = super().build_hooks()
        
        if self.cfg.mapper == "DatasetMapper_LatentRep":
            mapper = DatasetMapper_LatentRep(self.cfg, True)
        else:
            mapper = DatasetMapper(self.cfg, True)
        
        hooks.insert(-1, LossEvalHook(
            self.cfg.TEST.EVAL_PERIOD,
            #100, # Frequency of calculation - every 100 iterations here
            self.model,
            build_detection_test_loader(
                self.cfg,
                self.cfg.DATASETS.TEST[0],
                # DatasetMapper(self.cfg, True)
                mapper
            )
        ))
        if self.cfg.SOLVER.BEST_CHECKPOINTER and comm.is_main_process():
            hooks.append(BestCheckpointer(
                self.cfg.TEST.EVAL_PERIOD,
                self.checkpointer,
                self.cfg.SOLVER.BEST_CHECKPOINTER.METRIC,
                mode=self.cfg.SOLVER.BEST_CHECKPOINTER.MODE
                ))


        hooks = hooks[:-2] + hooks[-2:][::-1]

        return hooks
    
    def build_writers(self):
        """
        Build a list of writers to be used using :func:`default_writers()`.
        If you'd like a different list of writers, you can overwrite it in
        your trainer.

        Returns:
            list[EventWriter]: a list of :class:`EventWriter` objects.
        """
        writers_list = default_writers(self.cfg.OUTPUT_DIR, self.max_iter) 
        self.tensorboard_writer = writers_list[-1]
        return writers_list
    
    def pre_after_backward(self):
        if self.cfg.get("plot_grads", None) is not None and self.cfg.plot_grads.enabled and self.iter > 0 and (self.iter % self.cfg.plot_grads.period == 0):
            from plot_grads import grads_plot_and_write_tensorboard
            start_time_grads = time.time()
            for n,_ in self.model.named_children():
                if isinstance(getattr(self.model,n),torch.nn.ModuleList):
                    for i,module in enumerate(getattr(self.model,n)):
                        grads_plot_and_write_tensorboard(module.named_parameters(),self.tensorboard_writer._writer,self.iter,self.iter,n+"_"+str(i),self.cfg.plot_grads.grad_stats_path,self.cfg.plot_grads.run_name)
                else:
                    grads_plot_and_write_tensorboard(getattr(self.model,n).named_parameters(),self.tensorboard_writer._writer,self.iter,self.iter,n,self.cfg.plot_grads.grad_stats_path,self.cfg.plot_grads.run_name)
            print("Plotting and writing to tensorboard: "+str(time.time()-start_time_grads) +" s")
    
    def visualize_test_predictions(self, num_samples=5):
        """
        Adapted visualization logic to show predictions and GT on the 1x original image.
        """
        logger = logging.getLogger(__name__)
        self.model.eval()
        
        # 1. Setup Dataset and Metadata
        inference_dataset_name = self.cfg.DATASETS.TEST[0]
        dataset_custom = DatasetCatalog.get(inference_dataset_name)
        
        # Clone metadata to avoid corrupting global state
        metadata = copy.deepcopy(MetadataCatalog.get(inference_dataset_name))
        del metadata.thing_classes
        del metadata.thing_dataset_id_to_contiguous_id
        metadata.thing_classes = ["mito", "mito_pred"]
        metadata.thing_dataset_id_to_contiguous_id = {1: 0, 2: 1}
        metadata.thing_colors = [(0, 0, 255), (255, 0, 0)] # Blue for GT, Red for Pred

        # 2. Setup Output Directory
        inference_output_dir = os.path.join(self.cfg.OUTPUT_DIR, f"plots_iter_{self.iter}")
        os.makedirs(inference_output_dir, exist_ok=True)

        # 3. Sample and Process
        samples = random.sample(dataset_custom, min(num_samples, len(dataset_custom)))
        
        for i, dataset_dict in enumerate(samples):
                # --- Path Logic (as per your code) ---
                input_name = os.path.basename(dataset_dict["file_name"])
                if hasattr(self.cfg, "Formatting"):
                    f = self.cfg.Formatting
                    if f.Input_Suffix == "standard":
                        orig_suffix = f'_{dataset_dict["width"]}x{dataset_dict["height"]}_{f.Input_Format}'
                        if (self.cfg.MODEL.LatentRepBridge.MultiScale.enabled and 
                            float(self.cfg.MODEL.LatentRepBridge.MultiScale.scale) != 1.0):
                            orig_suffix = f'_{int(dataset_dict["width"]/2)}x{int(dataset_dict["height"]/2)}_{f.Input_Format}'
                        suffix = f'_{f.Input_bpp}.{f.Input_Extension}' if orig_suffix in input_name else \
                                 f'{orig_suffix}_{f.Input_bpp}.{f.Input_Extension}'
                    elif f.Input_Suffix == "bpp":
                        suffix = f'_{f.Input_bpp}.{f.Input_Extension}'
                    else:
                        suffix = f.Input_Suffix
                    new_input_name = f.Input_Prefix + input_name.split('.')[0] + suffix
                    new_file_name = os.path.join(os.path.dirname(dataset_dict["file_name"]), new_input_name)
                else:
                    new_file_name = dataset_dict["file_name"]

                # --- Loading Logic ---
                # image_to_model: scaled or latent representation
                # if self.cfg.DATASET.USE_LATREP:
                lat_rep = torch.load(new_file_name)
                image_to_model = lat_rep[0]
                # else:
                #     img_data = cv2.imread(new_file_name)
                #     image_to_model = torch.as_tensor(np.ascontiguousarray(img_data.transpose(2, 0, 1)))

                # --- Inference ---
                # We provide the ORIGINAL height/width so the model scales boxes back to 1x
                inputs = {
                    "image": image_to_model, 
                    "height": dataset_dict["height"], 
                    "width": dataset_dict["width"]
                }
                
                with torch.no_grad():
                    outputs = self.model([inputs])[0]

                # --- Load Original 1x Image for Visualization ---
                images_set = inference_dataset_name.split("_")[-1]
                # Assuming this path is in your cfg
                # orig_imgs_dir = self.cfg.DATASET.DIRECTORY[images_set]["orig_images_dir"]
                Directory = {
                    # # Lucchi++ paths
                    # "train": {
                    #     "orig_images_dir": cdip_paths.DATA + "/Lucchi++/For_JPEG_AI/train",
                    #     "images_dir": cdip_paths.JPEGAI_DATA + "/results_Test_In_Lucchi++/8bits_sRGB/JPEG-AI/high_op_tools_on_LatRep_trainSet/lat_rep",
                    #     "json_file": cdip_paths.WORKSPACE + "/Detectron2/train_detetron2_lucchi.json"
                    # },
                    # "val": {
                    #     "orig_images_dir": cdip_paths.DATA + "/Lucchi++/For_JPEG_AI/val",
                    #     "images_dir": cdip_paths.JPEGAI_DATA + "/results_Test_In_Lucchi++/8bits_sRGB/JPEG-AI/high_op_tools_on_LatRep_valSet/lat_rep",
                    #     "json_file": cdip_paths.WORKSPACE + "/Detectron2/valid_detetron2_lucchi.json"
                    # },
                    # "test": {
                    #     "orig_images_dir": cdip_paths.DATA + "/Lucchi++/Lucchi++/Test_In",
                    #     "images_dir": cdip_paths.JPEGAI_DATA + "/results_Test_In_Lucchi++/8bits_sRGB/JPEG-AI/high_op_tools_on_LatRep_testSet/lat_rep",
                    #     "json_file": cdip_paths.WORKSPACE + "/Detectron2/test_detetron2_lucchi.json"
                    # }
                    # Kasthuri++ paths
                    "train": {
                        "orig_images_dir": cdip_paths.DATA + "/Kasthuri++/For_JPEG_AI/train_Padding_1664x1536",
                        "images_dir": cdip_paths.JPEGAI_DATA + "/results_Test_In_Kasthuri++/8bits_sRGB/JPEG-AI/high_op_tools_on_LatRep_train_Padding_1664x1536/lat_rep",
                        "json_file": cdip_paths.DATA + "/Kasthuri++/For_JPEG_AI/train_Padding_1664x1536.json"
                    },
                    "val": {
                        "orig_images_dir": cdip_paths.DATA + "/Kasthuri++/For_JPEG_AI/val_Padding_1664x1536",
                        "images_dir": cdip_paths.JPEGAI_DATA + "/results_Test_In_Kasthuri++/8bits_sRGB/JPEG-AI/high_op_tools_on_LatRep_val_Padding_1664x1536/lat_rep",
                        "json_file": cdip_paths.DATA + "/Kasthuri++/For_JPEG_AI/val_Padding_1664x1536.json"
                    },
                    "test": {
                        "orig_images_dir": cdip_paths.DATA + "/Kasthuri++/For_JPEG_AI/test_Padding_1664x1536",
                        "images_dir": cdip_paths.JPEGAI_DATA + "/results_Test_In_Kasthuri++/8bits_sRGB/JPEG-AI/high_op_tools_on_LatRep_test_Padding_1664x1536/lat_rep",
                        "json_file": cdip_paths.DATA + "/Kasthuri++/For_JPEG_AI/test_Padding_1664x1536.json"
                    }
                }
                orig_imgs_dir = Directory[images_set]["orig_images_dir"]
                orig_img_path = os.path.join(orig_imgs_dir, input_name)
                original_image = cv2.imread(orig_img_path)
                
                scale = 2
                original_image = cv2.resize(original_image, (int(original_image.shape[1]*scale), int(original_image.shape[0]*scale)))

                # --- Plot 1: Predictions ---
                # Increment classes to 1 to use "mito_pred" color/label
                preds = outputs["instances"].to("cpu")
                preds.pred_classes += 1 
                
                v_pred = Visualizer(original_image[:, :, ::-1], metadata=metadata, scale=0.5)
                out_pred = v_pred.draw_instance_predictions(preds, jittering=False)
                
                plt.figure(figsize=(10,10))
                plt.imshow(out_pred.get_image())
                plt.title(f"Iter {self.iter} - Prediction")
                plt.axis('off')
                plt.savefig(os.path.join(inference_output_dir, f"inference_{i}.png"), bbox_inches='tight')
                plt.close()

                # --- Plot 2: Ground Truth ---
                # v_gt = Visualizer(original_image[:, :, ::-1], metadata=metadata, scale=0.5)
                out_gt = v_pred.draw_dataset_dict(dataset_dict)
                
                plt.figure(figsize=(10,10))
                plt.imshow(out_gt.get_image())
                plt.title(f"Iter {self.iter} - Ground Truth")
                plt.axis('off')
                plt.savefig(os.path.join(inference_output_dir, f"groundTruth_{i}.png"), bbox_inches='tight')
                plt.close()
                print(f"Saved visualizations for sample {i} in {inference_output_dir}")

        self.model.train()
    
    def __train(self, start_iter: int, max_iter: int):
        """
        Args:
            start_iter, max_iter (int): See docs above
        """
        logger = logging.getLogger(__name__)
        logger.info("Starting training from iteration {}".format(start_iter))

        self.iter = self.start_iter = start_iter
        self.max_iter = max_iter
        
        self._trainer.pre_after_backward = lambda: self.pre_after_backward()

        if self.cfg.SOLVER.get("EARLY_STOPPING", None) is not None:
            self.early_stopping = gf.EarlyStopping(
                patience=self.cfg.SOLVER.EARLY_STOPPING.PATIENCE,
                verbose=self.cfg.SOLVER.EARLY_STOPPING.VERBOSE,
                delta=self.cfg.SOLVER.EARLY_STOPPING.DELTA,
                path=self.cfg.SOLVER.EARLY_STOPPING.PATH,
                trace_func=logging.info, 
                save_best=self.cfg.SOLVER.EARLY_STOPPING.SAVE_BEST)
        else:
            self.early_stopping = None
        with EventStorage(start_iter) as self.storage:
            try:
                self.before_train()
                for self.iter in range(start_iter, max_iter):
                    self.before_step()
                    self.run_step()
                    self.after_step()
                    if self.iter > 0 and self.iter % self.cfg.TEST.EVAL_PERIOD == 0:
                        # # 1. Run the visualization helper
                        # if comm.is_main_process():
                        #     self.visualize_test_predictions(num_samples=1)

                        # 2. Early stopping check
                        if self.early_stopping is not None: 
                            self.early_stopping(self.storage._latest_scalars[self.cfg.SOLVER.EARLY_STOPPING.METRIC][0], self.model)
                            if self.early_stopping.early_stop:
                                logger.info("Early stopping activated.")
                                break
                # self.iter == max_iter can be used by `after_train` to
                # tell whether the training successfully finished or failed
                # due to exceptions.
                self.iter += 1
            except Exception:
                logger.exception("Exception during training:")
                raise
            finally:
                self.after_train()
    
    def train(self):
        """
        Run training.

        Returns:
            OrderedDict of results, if evaluation is enabled. Otherwise None.
        """
        self.__train(self.start_iter, self.max_iter)
        if len(self.cfg.TEST.EXPECTED_RESULTS) and comm.is_main_process():
            assert hasattr(
                self, "_last_eval_results"
            ), "No evaluation results obtained during training!"
            verify_results(self.cfg, self._last_eval_results)
            return self._last_eval_results