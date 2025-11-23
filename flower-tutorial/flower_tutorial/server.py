# server.py
import flwr as fl


def fit_config(server_round: int):
    """每一轮训练发送给客户端的配置，比如 lr、local epochs 等"""
    config = {
        "lr": 0.01,      # 学习率
        "local_epochs": 1,
    }
    return config


def get_evaluate_config(server_round: int):
    """发送给客户端的评估配置（这里可以为空或自定义）"""
    return {}


if __name__ == "__main__":
    # 定义 FedAvg 策略
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=0.5,           # 每轮选择 50% 客户端做训练
        fraction_evaluate=1.0,      # 全部客户端做评估
        min_fit_clients=2,          # 每轮至少需要 2 个 client 参与训练
        min_evaluate_clients=2,     # 每轮至少需要 2 个 client 参与评估
        min_available_clients=2,    # 至少要有 2 个 client 连上来才开始
        on_fit_config_fn=fit_config,
        on_evaluate_config_fn=get_evaluate_config,
    )

    # 启动服务器
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=3),
        strategy=strategy,
    )
