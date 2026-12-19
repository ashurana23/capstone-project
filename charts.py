import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    means = closed(tickets).groupby("city")["resolution_hours"].mean().loc[METROS]
    fig, ax = plt.subplots()
    ax.bar(means.index, means.values)
    ax.set_ylim(bottom=0)                                                   
    ax.set_ylabel("Mean resolution hours")
    ax.set_title(f"Hyderabad is slowest at {means['Hyderabad']:.1f} hours, Bengaluru fastest at {means['Bengaluru']:.1f}")
    return fig


def chart_resolution_hist(tickets):
    hours = closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots()
    ax.hist(hours, bins=30)
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Tickets")
    ax.set_title(f"Most tickets close fast: median {hours.median():.1f} h, but a long tail pulls the mean to {hours.mean():.1f} h")
    return fig


def chart_corr_heatmap(features):
    corr = features.select_dtypes("number").corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.columns)
    fig.colorbar(image)
    top = corr["churned"].drop("churned").abs().idxmax()
    ax.set_title(f"Strongest link to churn: {top} (r = {corr.loc[top, 'churned']:.2f})")
    fig.tight_layout()
    return fig