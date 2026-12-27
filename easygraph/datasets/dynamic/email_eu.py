from easygraph.datasets.dynamic.load_dataset import _DynamicDataset
from easygraph.datasets.dynamic.load_dataset import request_json_from_url


class Email_Eu(_DynamicDataset):
    _dataset_name = "email-eu"
    _urls = {
        "email-eu": "easygraph-data-email-eu/-/raw/main/email-eu.json?inline=false",
    }

    def download(self):
        self.load_data = request_json_from_url(self.url)
