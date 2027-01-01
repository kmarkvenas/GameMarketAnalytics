import matplotlib.pyplot as plt

def bar_chart(data, x, y, title, xlabel="", ylabel=""):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(data[x].astype(str), data[y])
    ax.set_title(title)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    return fig

def line_chart(data, x, y, title, xlabel="", ylabel=""):
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(data[x], data[y], marker="o")
    ax.set_title(title)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    fig.tight_layout()
    return fig
