"""Print every model preset with its size: `python -m scripts.count_params`."""
from nano_lm.config import PRESETS


def main() -> None:
    print(f"{'preset':<11}{'params':>10}{'non-emb':>10}{'layers':>8}{'dim':>6}{'heads':>8}{'kv':>4}{'ffn':>7}{'ctx':>6}")
    for n, c in PRESETS.items():
        print(f"{n:<11}{c.num_params() / 1e6:>9.1f}M{c.num_params(False) / 1e6:>9.1f}M{c.n_layers:>8}{c.dim:>6}"
              f"{c.n_heads:>8}{c.n_kv_heads:>4}{c.ffn_dim:>7}{c.max_seq_len:>6}")


if __name__ == "__main__":
    main()
