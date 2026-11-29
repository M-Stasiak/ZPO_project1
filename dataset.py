import torchvision


class WoolInsulationPipesDataset(torchvision.datasets.ImageFolder):

    def find_classes(self, directory):
        return ["good", "defect"], {"good": 0, "defect": 1}