from easygraph.datasets.dynamic.load_dataset import _DynamicDataset
from easygraph.datasets.dynamic.load_dataset import request_json_from_url


class Email_Enron(_DynamicDataset):
    _dataset_name = "email-enron"
    _urls = {
        "email-enron": (
            "easygraph-data-email-enron/-/raw/main/email-enron.json?inline=false"
        ),
        "email-eu": "easygraph-data-email-eu/-/raw/main/email-eu.json?inline=false",
    }

    def download(self):
        self.load_data = request_json_from_url(self.url)
