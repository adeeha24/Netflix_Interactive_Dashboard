"""Netflix catalogue analytics — Streamlit and Plotly."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

RED = "#E50914"
PINK = "#FF5360"
GREY = "#8F9299"
PANEL = "#19191D"
TEXT = "#F5F5F7"
GRID = "#303037"
TYPE_COLORS = {"Movie": RED, "TV Show": GREY}
ROOT = Path(__file__).resolve().parent
REQUIRED = {
    "show_id", "type", "title", "director", "cast", "country", "date_added",
    "release_year", "rating", "duration", "listed_in", "description"
}
EXPORT_COLS = [
    "show_id", "type", "title", "director", "cast", "country",
    "date_added", "release_year", "rating", "duration", "listed_in", "description"
]


def split_tags(value):
    """Return distinct comma-separated tags; retain an explicit missing group."""
    if pd.isna(value):
        return ["Unknown"]
    result = list(dict.fromkeys(part.strip() for part in str(value).split(",") if part.strip()))
    return result or ["Unknown"]


def clean_data(raw):
    """Clean fields without dropping titles solely because metadata is missing."""
    missing = REQUIRED.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
    df = raw.copy().drop_duplicates(subset="show_id").reset_index(drop=True)
    text_fields = REQUIRED - {"release_year"}
    for col in text_fields:
        df[col] = df[col].astype("string").str.strip().replace("", pd.NA)

    # The supplied file contains three minute values accidentally stored in rating.
    misplaced = df["rating"].str.fullmatch(r"\d+\s*min", case=False, na=False)
    needs_duration = misplaced & df["duration"].isna()
    df.loc[needs_duration, "duration"] = df.loc[needs_duration, "rating"]
    df.loc[misplaced, "rating"] = pd.NA

    df["date_added"] = pd.to_datetime(
        df["date_added"], format="%B %d, %Y", errors="coerce"
    )
    df["year_added"] = df["date_added"].dt.year.astype("Int64")
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce").astype("Int64")
    for col in ["rating", "director", "cast", "country", "listed_in", "description", "duration"]:
        df[col] = df[col].fillna("Unknown")
    df["country_tags"] = df["country"].apply(split_tags)
    df["genre_tags"] = df["listed_in"].apply(split_tags)
    minutes = df["duration"].str.extract(r"(?i)^(\d+)\s*min\s*$", expand=False)
    seasons = df["duration"].str.extract(r"(?i)^(\d+)\s*seasons?\s*$", expand=False)
    df["movie_minutes"] = pd.to_numeric(minutes, errors="coerce").where(df["type"].eq("Movie"))
    df["tv_seasons"] = pd.to_numeric(seasons, errors="coerce").where(df["type"].eq("TV Show"))
    return df


def filter_data(df, types=(), years=None, countries=(), genres=(), ratings=(), query=""):
    """Apply AND between filters; multiple selections within a filter use OR."""
    mask = pd.Series(True, index=df.index)
    if types:
        mask &= df["type"].isin(types)
    if years is not None:
        mask &= df["release_year"].between(years[0], years[1]).fillna(False)
    if countries:
        wanted = set(countries)
        mask &= df["country_tags"].apply(lambda tags: bool(wanted.intersection(tags)))
    if genres:
        wanted = set(genres)
        mask &= df["genre_tags"].apply(lambda tags: bool(wanted.intersection(tags)))
    if ratings:
        mask &= df["rating"].isin(ratings)
    if query.strip():
        mask &= df["title"].str.contains(query.strip(), case=False, regex=False, na=False)
    return df.loc[mask].copy()


def tag_counts(df, field, label):
    """One count per title-tag pair; co-productions count in each listed country."""
    return (
        df[field].explode().dropna().value_counts().rename_axis(label)
        .reset_index(name="Titles")
    )


def known_options(df, field):
    return sorted(set(df[field].explode().dropna().tolist()))


def style(fig, height=320):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=PANEL, plot_bgcolor=PANEL,
        font=dict(color=TEXT, family="Arial, sans-serif", size=12),
        margin=dict(l=15, r=20, t=20, b=20), height=height,
        legend=dict(orientation="h", y=1.04, x=0, title_text=""),
        hoverlabel=dict(bgcolor="#222228", font_color=TEXT),
        modebar=dict(bgcolor=PANEL, color="#B9B9BF", activecolor=PINK),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    return fig


def mix_chart(df):
    agg = df["type"].value_counts().rename_axis("Type").reset_index(name="Titles")
    fig = px.pie(
        agg, names="Type", values="Titles", hole=0.68,
        color="Type", color_discrete_map=TYPE_COLORS,
    )
    fig.update_traces(
        textinfo="percent", textposition="outside",
        hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>",
        marker=dict(line=dict(color=PANEL, width=2)),
    )
    fig.add_annotation(x=0.5, y=0.5, text=f"<b>{len(df):,}</b><br>titles",
                       showarrow=False, font=dict(size=17, color=TEXT))
    return style(fig)


def year_chart(df, field, axis_label):
    dated = df.dropna(subset=[field])
    if dated.empty:
        return None
    agg = dated.groupby([field, "type"], observed=True).size().reset_index(name="Titles")
    # Insert years with zero titles for each observed content type.
    years = range(int(agg[field].min()), int(agg[field].max()) + 1)
    all_pairs = pd.MultiIndex.from_product([years, sorted(agg["type"].unique())],
                                           names=[field, "type"])
    agg = agg.set_index([field, "type"]).reindex(all_pairs, fill_value=0).reset_index()
    fig = px.line(agg, x=field, y="Titles", color="type", markers=True,
                  color_discrete_map=TYPE_COLORS,
                  labels={field: axis_label, "type": "Type"})
    fig.update_traces(line=dict(width=3), marker=dict(size=5))
    fig.update_xaxes(tickformat="d")
    fig.update_yaxes(rangemode="tozero")
    return style(fig)


def ranked_bar(agg, label, limit=10):
    top = agg.nlargest(limit, "Titles").sort_values("Titles")
    if top.empty:
        return None
    fig = px.bar(top, x="Titles", y=label, orientation="h", text_auto=True,
                 color_discrete_sequence=[RED])
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=[0, int(top["Titles"].max()) * 1.22], showgrid=True)
    fig.update_yaxes(title_text="", categoryorder="total ascending", showgrid=False)
    return style(fig, height=max(320, 30 * len(top) + 90))


def ratings_chart(df):
    agg = df.groupby(["rating", "type"], observed=True).size().reset_index(name="Titles")
    order = agg.groupby("rating")["Titles"].sum().sort_values(ascending=False).index.tolist()
    fig = px.bar(agg, x="rating", y="Titles", color="type", barmode="stack",
                 color_discrete_map=TYPE_COLORS,
                 category_orders={"rating": order},
                 labels={"rating": "Content rating", "type": "Type"})
    fig.update_xaxes(tickangle=-35)
    return style(fig, 350)


def movie_duration_chart(df):
    valid = df.dropna(subset=["movie_minutes"])
    if valid.empty:
        return None
    fig = px.histogram(valid, x="movie_minutes", nbins=25,
                       color_discrete_sequence=[RED],
                       labels={"movie_minutes": "Duration (minutes)"})
    fig.update_yaxes(title_text="Movies")
    fig.update_traces(marker_line_color=PANEL, marker_line_width=1)
    return style(fig)


def seasons_chart(df):
    valid = df.dropna(subset=["tv_seasons"])
    if valid.empty:
        return None
    agg = valid.groupby("tv_seasons").size().reset_index(name="Titles").sort_values("tv_seasons")
    fig = px.bar(agg, x="tv_seasons", y="Titles", color_discrete_sequence=[RED],
                 labels={"tv_seasons": "Number of seasons"}, text_auto=True)
    fig.update_xaxes(dtick=1, tickformat="d")
    fig.update_yaxes(title_text="TV shows")
    fig.update_traces(textposition="outside", cliponaxis=False)
    return style(fig)


def show_chart(fig, key):
    if fig is None:
        st.info("No data is available for this chart under the current filters.")
    else:
        st.plotly_chart(fig, theme=None, width="stretch", key=key,
                        config={"displaylogo": False, "scrollZoom": False})


def reset_filters():
    for key in ("content_types", "years", "countries", "genres", "ratings", "query"):
        st.session_state.pop(key, None)


@st.cache_data(show_spinner=False)
def load_csv(path, modified_ns):
    # Timestamp participates in the cache key, refreshing on file changes.
    return clean_data(pd.read_csv(path))


def main():
    st.set_page_config(
        page_title="Netflix Catalogue Analytics",
        page_icon="🎬", layout="wide", initial_sidebar_state="expanded"
    )
    st.markdown("""
    <style>
    .stApp {background: #0B0B0D;}
    [data-testid="stSidebar"] {background: #151518; border-right: 1px solid #2F2F34;}
    [data-testid="stMetric"] {
        background: #19191D; border: 1px solid #303037;
        border-top: 3px solid #E50914; border-radius: 12px; padding: 18px;
    }
    [data-testid="stMetricValue"] {color: #FAFAFA; font-weight: 750;}
    .block-container {padding-top: 2.25rem; padding-bottom: 2rem; max-width: 1500px;}
    .brand-title {font-size: clamp(1.6rem, 3.4vw, 2.8rem); margin: 0;
        font-weight: 800; line-height: 1.12; letter-spacing: -0.045em;}
    .brand-title span {color: #E50914;}
    .brand-subtitle {color: #ADADB5; margin: 0.5rem 0 1.2rem;}
    </style>
    """, unsafe_allow_html=True)

    path = ROOT / "netflix_titles.csv"
    if not path.exists():
        st.error("Place netflix_titles.csv next to app.py, then restart the app.")
        st.stop()
    try:
        df = load_csv(str(path), path.stat().st_mtime_ns)
    except Exception as exc:
        st.error(f"Unable to load the dataset: {exc}")
        st.stop()

    if df.empty or df["release_year"].dropna().empty:
        st.error("The dataset needs at least one title with a valid release year.")
        st.stop()

    min_year, max_year = int(df["release_year"].min()), int(df["release_year"].max())
    with st.sidebar:
        st.header("Filters")
        st.button("Reset filters", on_click=reset_filters, width="stretch")
        selected_types = st.multiselect(
            "Content type", sorted(df["type"].dropna().unique()), key="content_types",
            placeholder="All types"
        )
        if min_year != max_year:
            years = st.slider("Release year", min_year, max_year,
                              (min_year, max_year), key="years")
        else:
            years = (min_year, max_year)
            st.caption(f"Release year: {min_year}")
        countries = st.multiselect("Country", known_options(df, "country_tags"),
                                   key="countries", placeholder="All countries")
        genres = st.multiselect("Genre", known_options(df, "genre_tags"),
                                key="genres", placeholder="All genres")
        ratings = st.multiselect("Content rating", sorted(df["rating"].unique()),
                                 key="ratings", placeholder="All ratings")
        query = st.text_input("Search titles", placeholder="Enter a title…", key="query")
        st.caption("Leave a multi-select empty to include every value.")

    filtered = filter_data(df, selected_types, years, countries, genres, ratings, query)
    st.markdown(
        '<h1 class="brand-title"><span>Netflix</span> Catalogue Analytics</h1>'
        '<p class="brand-subtitle">Explore the movies, series and catalogue patterns in this historical dataset.</p>',
        unsafe_allow_html=True
    )
    st.caption(f"Showing {len(filtered):,} of {len(df):,} titles · Dataset snapshot, not the live Netflix catalogue")

    if filtered.empty:
        st.warning("No titles match the selected filters. Change them or choose Reset filters.")
        st.stop()

    movies = int(filtered["type"].eq("Movie").sum())
    tv = int(filtered["type"].eq("TV Show").sum())
    country_agg = tag_counts(filtered, "country_tags", "Country")
    known_countries = country_agg[country_agg["Country"].ne("Unknown")]
    genre_agg = tag_counts(filtered, "genre_tags", "Genre")
    known_genres = genre_agg[genre_agg["Genre"].ne("Unknown")]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total titles", f"{len(filtered):,}")
    k2.metric("Movies", f"{movies:,}", help=f"{movies / len(filtered):.1%} of filtered titles")
    k3.metric("TV shows", f"{tv:,}", help=f"{tv / len(filtered):.1%} of filtered titles")
    k4.metric("Known countries", f"{len(known_countries):,}",
              help="Distinct known country tags, excluding missing values")

    overview, patterns, explorer = st.tabs(["Overview", "Content patterns", "Title explorer"])

    with overview:
        left, right = st.columns([1, 1.65])
        with left:
            st.subheader("Movies vs. TV shows")
            show_chart(mix_chart(filtered), "mix")
        with right:
            st.subheader("Catalogue additions by year")
            show_chart(year_chart(filtered, "year_added", "Year added"), "added")
            st.caption(f"Based on {filtered['date_added'].notna().sum():,} dated titles. "
                       "These are additions recorded in the dataset, not net catalogue growth.")
        left, right = st.columns(2)
        with left:
            st.subheader("Top 10 genres")
            show_chart(ranked_bar(known_genres, "Genre"), "genres_chart")
        with right:
            st.subheader("Top 10 countries")
            show_chart(ranked_bar(known_countries, "Country"), "countries_chart")
        st.caption("Genre and country counts include each listed tag; a title can count in multiple "
                   "categories. Unknown tags are excluded from rankings.")

    with patterns:
        st.subheader("Release year distribution")
        show_chart(year_chart(filtered, "release_year", "Release year"), "released")
        st.caption("Release year describes when a title was released, not when it joined Netflix.")
        st.subheader("Content ratings")
        show_chart(ratings_chart(filtered), "rating_chart")
        st.caption("Ratings indicate content classification, not audience review scores.")
        left, right = st.columns(2)
        with left:
            st.subheader("Movie lengths")
            show_chart(movie_duration_chart(filtered), "minutes_chart")
            mins = filtered["movie_minutes"].dropna()
            if not mins.empty:
                st.caption(f"Median movie length: {mins.median():.0f} minutes · {len(mins):,} valid durations")
        with right:
            st.subheader("TV show seasons")
            show_chart(seasons_chart(filtered), "seasons_chart")
            seasons = filtered["tv_seasons"].dropna()
            if not seasons.empty:
                st.caption(f"Median number of seasons: {seasons.median():.0f} · {len(seasons):,} valid records")

    with explorer:
        st.subheader("Browse filtered titles")
        display_cols = ["title", "type", "release_year", "rating", "duration", "country", "listed_in", "date_added"]
        records = filtered.sort_values(["title", "release_year"])
        st.dataframe(records[display_cols], hide_index=True, width="stretch",
                     column_config={
                         "title": "Title", "type": "Type", "release_year": "Release year",
                         "rating": "Rating", "duration": "Duration", "country": "Country",
                         "listed_in": "Genres", "date_added": st.column_config.DateColumn("Date added"),
                     })
        st.download_button("Download filtered CSV",
                           data=records[EXPORT_COLS].to_csv(index=False).encode("utf-8"),
                           file_name="netflix_filtered.csv", mime="text/csv")
        st.subheader("Title details")
        labels = {
            row.show_id: f"{row.title} ({row.release_year}) · {row.type} · {row.show_id}"
            for row in records.itertuples(index=False)
        }
        choice = st.selectbox("Choose a title", options=list(labels), index=None,
                              format_func=labels.get, placeholder="Search for a title…")
        if choice is not None and choice in labels:
            item = records.loc[records["show_id"].eq(choice)].iloc[0]
            st.markdown(f"**{item['title']}**")
            st.write(f"{item['type']} · {item['release_year']} · {item['rating']} · {item['duration']}")
            st.write(item["description"])
            st.write(f"Director: {item['director']}")
            st.write(f"Cast: {item['cast']}")
            st.write(f"Countries: {item['country']}")
            st.write(f"Genres: {item['listed_in']}")

    st.divider()
    with st.expander("Data notes and cleaning"):
        st.write("Source: supplied historical Netflix catalogue CSV. "
                 "Missing metadata is labelled Unknown; invalid or missing dates are excluded from the "
                 "addition trend; duration-like values misplaced in ratings were corrected. "
                 "Multiple genres/countries are split into distinct tags.")
        st.write("The file contains neither viewership nor revenue, so the dashboard does not "
                 "infer popularity or financial performance.")
        st.caption("Independent student visualization project; not affiliated with Netflix.")


if __name__ == "__main__":
    main()
