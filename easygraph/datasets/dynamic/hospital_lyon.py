from easygraph.datasets.dynamic.load_dataset import _DynamicDataset
from easygraph.datasets.dynamic.load_dataset import request_json_from_url


class Hospital_Lyon(_DynamicDataset):
    _dataset_name = "hospital_lyon"
    _urls = {
        "hospital_lyon": (
            "easygraph-data-hospital-lyon/-/raw/main/hospital-lyon.json?ref_type=heads&inline=false"
        ),
    }

    def download(self):
        self.load_data = request_json_from_url(self.url)
