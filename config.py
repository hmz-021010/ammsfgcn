from configparser import ConfigParser


class Config:
    def __init__(self, config_file):
        parser = ConfigParser()
        with config_file.open(encoding="utf-8") as stream:
            parser.read_file(stream)

        model = parser["Model_Setup"]
        data = parser["Data_Setting"]
        self.epochs = model.getint("epochs")
        self.lr = model.getfloat("lr")
        self.weight_decay = model.getfloat("weight_decay")
        self.k = model.getint("k")
        self.nhid1 = model.getint("nhid1")
        self.nhid2 = model.getint("nhid2")
        self.dropout = model.getfloat("dropout")
        self.beta = model.getfloat("beta")
        self.theta = model.getfloat("theta")
        self.no_cuda = model.getboolean("no_cuda")
        self.no_seed = model.getboolean("no_seed", fallback=False)
        self.seed = model.getint("seed")

        root = config_file.parent.parent
        self.n = data.getint("n")
        self.fdim = data.getint("fdim")
        self.class_num = data.getint("class_num")
        self.structgraph_path = root / data["structgraph_path"]
        self.featuregraph_path = root / data["featuregraph_path"]
        self.feature_path = root / data["feature_path"]
        self.label_path = root / data["label_path"]
        self.test_path = root / data["test_path"]
        self.train_path = root / data["train_path"]
