import torch
class Config:
    def __init__(self, args):
        self.data_dir = args.data_dir
        self.model_dir = args.model_dir
        self.output_dir = args.output_dir
        self.batch_size = args.batch_size
        self.learning_rate = args.learning_rate
        self.epochs = args.epochs
        self.max_length = args.max_length
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.seed = args.seed
        self.model_name = args.model
