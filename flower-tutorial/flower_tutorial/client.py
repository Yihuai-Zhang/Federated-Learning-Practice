# client.py
import argparse
import os

import flwr as fl
import numpy as np
import torch

from model_fl import Net, train, test, load_data

# 如果你想强制只用 3060，而且它是 GPU 1：
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLIENTS = 10  # 总共划分成多少个客户端（要和你想跑的 client 数对应）


def get_state_dict_params(model: torch.nn.Module):
    """把 PyTorch state_dict 转成 numpy list，给 Flower 用"""
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_state_dict_params(model: torch.nn.Module, parameters):
    """把 numpy list 填回 PyTorch state_dict"""
    state_dict = model.state_dict()
    new_state_dict = {}
    for (k, v), np_val in zip(state_dict.items(), parameters):
        tensor_val = torch.tensor(np_val)
        new_state_dict[k] = tensor_val
    model.load_state_dict(new_state_dict, strict=True)


class CifarClient(fl.client.NumPyClient):
    def __init__(self, cid: str):
        self.cid = int(cid)
        self.model = Net().to(DEVICE)
        self.trainloader, self.testloader = load_data(
            partition_id=self.cid,
            num_partitions=NUM_CLIENTS,
        )

    # === Flower 接口 ===

    def get_parameters(self, config):
        return get_state_dict_params(self.model)

    def set_parameters(self, parameters):
        set_state_dict_params(self.model, parameters)
        self.model.to(DEVICE)

    def fit(self, parameters, config):
        """本地训练"""
        self.set_parameters(parameters)

        lr = float(config.get("lr", 0.01))
        local_epochs = int(config.get("local_epochs", 1))

        train_loss = train(
            self.model,
            self.trainloader,
            epochs=local_epochs,
            lr=lr,
            device=DEVICE,
        )

        num_examples = len(self.trainloader.dataset)
        metrics = {"train_loss": float(train_loss)}

        return self.get_parameters({}), num_examples, metrics

    def evaluate(self, parameters, config):
        """本地评估"""
        self.set_parameters(parameters)
        loss, acc = test(self.model, self.testloader, device=DEVICE)
        num_examples = len(self.testloader.dataset)
        metrics = {"eval_loss": float(loss), "eval_acc": float(acc)}
        return float(loss), num_examples, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cid",
        type=int,
        required=True,
        help="Client ID (0 ~ NUM_CLIENTS-1)",
    )
    args = parser.parse_args()

    client = CifarClient(cid=str(args.cid))

    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080",
        client=client,
    )


if __name__ == "__main__":
    main()
