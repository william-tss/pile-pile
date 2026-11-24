# FineWeb2 Italian sample (Phase 2B)

## Source

- Dataset: [HuggingFaceFW/fineweb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), subset `ita_Latn`, split `train`.
- Revision (pinned): `af9c13333eb981300149d5ca60a8e9d659b276b9`.
- License: ODC-By 1.0 (see the dataset card); also subject to the terms of use of Common Crawl.
- Size of the subset: 85 train parquet files of about 4.8 GB each (about 400 GB of compressed text).

## How the sample was drawn

`scripts/sample_fineweb2.py` with seed 1234: 25 random train files, 2 random row groups
(1,000 documents each) per file, 100 random documents per row group: **5000 documents**,
about 70 MB downloaded in 57.4 s. Files are in `data/ita_sample/` (git-ignored):
`docs.jsonl` (sha256 `e2c009d56a5db2988265478350fde79c2dd6b84f7643e09a40dbb8062dcdbb83`), `metadata.json` (exact files, row groups and rows).

Command:

```bash
.venv/bin/python scripts/sample_fineweb2.py --out data/ita_sample
```

The sample is for inspection only and is not used for training.

## Automatic checks

| Check | Result |
|---|---|
| Duplicate ids / URLs inside the sample | none (5,000 distinct) |
| `language_score` (FineWeb2 language-ID confidence) | min 0.819, 10th percentile 0.976, median 0.994 |
| `minhash_cluster_size` > 1 (the document had near-duplicates that FineWeb2 removed, keeping one) | 57.8% of documents; max 1,466 |
| Crawl years | 2016–2024, most from 2020–2023 |
| Most frequent domains | it.answers.yahoo.com (10), tripadvisor.it (9), ecodibergamo.it (8), matrimonio.com (8): no domain dominates |
| Document length | see `notes/tokenizer_stats.md` |

## Reading 50 documents by hand (to do: team)

The 50 documents are in `data/ita_sample/read_50.md` (random pick with seed 50; full text, metadata
and URL). For each one, mark with `x` every problem that applies, and decide `keep`
(would we want this text in training: yes/no).

Problem columns:

- `boiler`: menus, cookie banners, navigation, lists of links, footer text
- `spam`: SEO spam, keyword lists, ads, product listings without prose
- `mt`: looks machine-translated (unnatural phrasing, literal calques)
- `adult`: adult or offensive content
- `lang`: large parts not in Italian
- `short`: too little real text to be useful

| # | line | url | chars | boiler | spam | mt | adult | lang | short | keep / note |
|---|---:|---|---:|---|---|---|---|---|---|---|
| 1 | 47 | [www.ncwork.net](http://www.ncwork.net/assicurazioni/auto/assicurazione-piu-economica/) | 2276 |x | | | | | | |
| 2 | 525 | [www.viaggiosostenibile.com](https://www.viaggiosostenibile.com/valorizzazione-rurale-campagna-diventa-narrazione/) | 4879 | | | | | | | |
| 3 | 564 | [limond.it](https://limond.it/products/1834-alighiero-e-boetti) | 1468 | | | | | | | |
| 4 | 698 | [www.winningendurance.it](https://www.winningendurance.it/2021/05/19/sport-e-solidarieta/) | 1133 | |x | | | | | |
| 5 | 699 | [tixianelectricshop.it](http://tixianelectricshop.it/1-5kw-solare/) | 1699 | |x | | | | | |
| 6 | 729 | [settenews.net](https://settenews.net/2022/05/14/analisi-del-mercato-globale-celiachia-crescita-dimensioni-quota-tendenze-previsioni-domanda-di-offerta-attori-di-spicco-tendenze-emergenti-opportunita-di-investimento-e-aspettative-di-entrate/) | 7650 |x | |x | | | | |
| 7 | 807 | [www.critamor.it](https://www.critamor.it/online/isole/) | 2880 | | | | | | | |
| 8 | 867 | [quattrotretre.it](https://quattrotretre.it/limportanza-di-chiamarsi-borja-valero/) | 8148 | | | | | | | |
| 9 | 963 | [www.arredamente.com](https://www.arredamente.com/doccia-walk-in-tutto-cio-che-ce-da-sapere/) | 3971 | | | | | | | |
| 10 | 1007 | [www.asi.it](https://www.asi.it/esplorazione/alte-energie/integral/) | 2936 |x | | | | | | |
| 11 | 1038 | [www.roccadisubiaco.it](http://www.roccadisubiaco.it/la-rocca/i-protagonisti/) | 7039 | | | | |x | |l'altra lingua è l'inglese, forse lo terrei |
| 12 | 1256 | [percorsidivino.blogspot.com](http://percorsidivino.blogspot.com/2011/05/sulla-critica-nel-mondo-del-vino.html) | 9651 | | | | | | | |
| 13 | 1549 | [www.campioniomaggio.it](https://www.campioniomaggio.it/alfemminile-tester-per-melascreen-siero-globale-ducray/) | 738 | | | | | | x| |
| 14 | 1648 | [www.altrogiornale.org](http://www.altrogiornale.org/forums/reply/53731/) | 18173 |x | | | | | | |
| 15 | 1715 | [bihive.co](https://bihive.co/delhi-servizio-di-incontri-per-lamicizia.html) | 7543 | |x | | | | | |
| 16 | 1822 | [edizionistudiomix.com](http://edizionistudiomix.com/da-issuu-mac-77.html) | 4126 | | | | |x | | |
| 17 | 1839 | [www.mediatrend.it](https://www.mediatrend.it/i-nostri-numeri/) | 911 | | | | | | x| |
| 18 | 1862 | [www.comozero.it](https://www.comozero.it/attualita/scuole-del-centro-la-dirigente-aspetto-le-certificazioni-dal-comune-2018-nessuna-risposta-commissione-in-arrivo/) | 2771 |x | | | | | | |
| 19 | 1987 | [www.radiosardegnaweb.csmwebmedia.com](https://www.radiosardegnaweb.csmwebmedia.com/oggi-conosciamo-i-corona/) | 5273 | | | | | | | |
| 20 | 2181 | [ekbloggethi.blogspot.com](http://ekbloggethi.blogspot.com/2009/06/prato-finalmente-chiude-arriva.html) | 2063 | | | | | | | |
| 21 | 2210 | [thatsmythinstyle.blogspot.com](http://thatsmythinstyle.blogspot.com/2009/12/and-nowstop-eatin.html) | 2352 | | | | |x | | |
| 22 | 2221 | [blog.modaedesign.com](http://blog.modaedesign.com/in-arrivo-week-end-di-fuoco-il-ministero-detta-il-decalogo-per-fronteggiare-il-caldo/) | 3559 | | | | | | | |
| 23 | 2600 | [news.ournet.it](http://news.ournet.it/story/ddl-concretezza-via-libera-del-senato-con-135-si-e-legge-b16bf9d8190612itit) | 897 | | | | | | | |
| 24 | 2617 | [www.modenatoday.it](https://www.modenatoday.it/eventi/bullismo-maiolo-baruffaldi-forum-monzani-10-marzo-2019.html) | 2514 | | | | | | | |
| 25 | 2695 | [www.zoomnews.it](http://www.zoomnews.it/2022/09/03/federconsumatori-abruzzo-velocizzazione-linea-ferroviaria-adriatica/) | 2593 | | | | | | | |
| 26 | 2704 | [www.centropagina.it](https://www.centropagina.it/author/lucia-montesi/) | 3986 | | | | | | | |
| 27 | 2739 | [www.contrispumanti.com](https://www.contrispumanti.com/it/vini/vino-spumante-rosso-dolce-380) | 1747 |x | | | | | | |
| 28 | 2765 | [www.angelomarotta.com](http://www.angelomarotta.com/category/miglioramento-personale/) | 1658 | | | | | | | |
| 29 | 2845 | [www.lastampa.it](https://www.lastampa.it/topnews/edizioni-locali/novara/2021/06/15/news/novara-slitta-ancora-la-scelta-del-nuovo-direttore-sportivo-restano-quattro-nomi-in-corsa-1.40392992?ref=ST-TNEL-P-2) | 400 | | | | | | | |
| 30 | 2847 | [www.idrosanitariabonomi.com](https://www.idrosanitariabonomi.com/it/produzione) | 1483 | | | | | | | |
| 31 | 2983 | [hotelmix.it](https://hotelmix.it/hotels/france/grasse-6684) | 1833 |x | | | | | | |
| 32 | 3374 | [www.solospettacolo.it](https://www.solospettacolo.it/04062012/grazie-max-pezzali/6281) | 2124 | | | | | | | |
| 33 | 3498 | [illuminacreative.it](https://illuminacreative.it/blog/dev/konstruktor-saitov-kakoi-luchshe/) | 2303 | | | | | | | |
| 34 | 3514 | [www.fregeneonline.com](https://www.fregeneonline.com/sicurezza-severini-e-baccini-servono-azioni-concrete/) | 931 | | | | | | | |
| 35 | 3525 | [www.corriromagna.it](http://www.corriromagna.it/cerco-idee-da-finanziare.html) | 10416 | | | | | | | |
| 36 | 3559 | [www.umbriajournal.com](https://www.umbriajournal.com/economia/istruzione-sanita/open-day-a-scienze-per-linvestigazione-e-la-sicurezza-in-modalita-on-line-375221/) | 3037 |x | | | | | | |
| 37 | 3627 | [www.insiemeperboffalora.it](https://www.insiemeperboffalora.it/tar-rifiuti-boffalora/) | 2916 |x | | | | | | |
| 38 | 3769 | [router-4g.it](https://router-4g.it/come-vedere-iptv-su-pc-i-migliori-programmi/) | 11967 | |x | | | | | |
| 39 | 3877 | [www.lanuovasardegna.it](https://www.lanuovasardegna.it/nuoro/cronaca/2017/03/13/news/abbanoa-no-ai-conguagli-impugniamo-la-sentenza-1.15027118) | 3957 | | | | | | | |
| 40 | 4065 | [persondeavelp.top](http://persondeavelp.top/Vertigini%20Durante%20Il%204%20%C2%B0%20Mese%20Di%20Gravidanza) | 4549 |x | | | | | | |
| 41 | 4076 | [lulamart.store](http://lulamart.store/Serbatoi%20Lp%20Usati) | 4122 | |x | | | | | |
| 42 | 4376 | [www.paesionline.it](https://www.paesionline.it/israele/monumenti-ed-edifici-storici-gerusalemme/museum-on-the-seam) | 917 | | | | | | | |
| 43 | 4412 | [it.readkong.com](https://it.readkong.com/page/un-mondo-di-viaggi-7487219) | 57712 | |x | | | | | |
| 44 | 4455 | [www.triesteprima.it](https://www.triesteprima.it/eventi/teatro/r-estate-in-armonia-2015-venerdi-31-luglio-fausto-e-margherita.html) | 1506 | |x | | | | | |
| 45 | 4561 | [mediterraneoforpeace.it](https://mediterraneoforpeace.it/giochi-con-vibratore-siti-per-conoscere-ragazzi-single/) | 20238 | | | |x | | | |
| 46 | 4744 | [www.bookcrossing.com](https://www.bookcrossing.com/journal/16574383) | 935 | | | | | | | |
| 47 | 4762 | [www.quotidiano.net](https://www.quotidiano.net/gossip/2008/04/21/82294-laura_chiatti_adoro_bambini.shtml) | 3324 | | | | | | | |
| 48 | 4947 | [www.barberinotavarnelle.it](https://www.barberinotavarnelle.it/novita/comunicati-stampa/ce-un-amico-ogni-museo-del-chianti) | 4201 | | | | | | | |
| 49 | 4948 | [www.fiscozen.it](https://www.fiscozen.it/guide/cespiti-immobiliare/) | 790 | | | | | | | |
| 50 | 4977 | [www.punto-informatico.it](https://www.punto-informatico.it/carta-di-credito-a-zero-spese-non-serve-aprire-un-nuovo-conto-con-carta-you/) | 2048 | | | | | | | |

## Summary (2026-11-24)

### Team annotations (as marked above)

23 of 50 documents (46%) have at least one problem: `boiler` 10, `spam` 7, `lang` 3, `short` 2,
`mt` 1, `adult` 1. The `keep` column was left empty (one note on #11).

### Second reading (Claude), to discuss

A second pass over the flagged documents (start, end, and lines that look like menus or
boilerplate) disagrees on some rows. The table above is left as the team marked it.

| # | Team | Second reading | Why |
|---:|---|---|---|
| 10 | boiler | none | Clean scientific prose (ASI page on INTEGRAL); no menu or footer lines found. |
| 37 | boiler | none | A local political leaflet in full sentences; only the last line is a contact line. |
| 18 | boiler | minor | News article; a single "GALLERY" line. |
| 4 | spam | none | Personal blog post about endurance riding. |
| 44 | spam | minor boiler | Event announcement in prose; only the last line ("stiamo caricando la mappa") is page residue. |
| 16 | lang | spam | Italian scraped/SEO text about Issuu downloads, with a cookie banner; not another language. |
| 21 | lang | none | Italian personal blog with an English post title. |

Clear problems on both readings: #1, #5, #6, #15, #27, #31, #40, #41, #43, #45 (keyword or SEO
pages, shop and hotel listings, a machine-translated market report, a brochure dump, adult content):
about 10–15 of 50 documents (20–30%), depending on the borderline rows.

### Simple filters tested on the 5,000-document sample

FineWeb2 already applies language identification, deduplication, and heuristic quality filters,
so what is left is harder to catch with rules. Example: dropping documents with 10 or more lines
of which less than 30% end with punctuation removes 9.4% of documents (11.7% of characters). On
the 50 read documents it catches #1, #26, #40, #41, #43, but it also drops #21 and #22 (good
Italian prose with hard line breaks) and misses #15 and #45, which are written in full sentences.
Rules like this are blunt: they cost good text and miss the worst spam.

### Source quality versus the English data

The 50B model was trained on Ultra-FineWeb (`openbmb/Ultra-FineWeb`, see `prepare_data.py`),
which is already selected by a quality classifier. Raw FineWeb2 Italian is only rule-filtered, so
"Italian vs English" would also be "unselected web text vs selected web text".

Candidate: [epfml/FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ) `ita_Latn`
(revision `c0c06e94fd3a44ae9e802b2b0fc533817601eb5e`, ODC-By, not gated). Per its dataset card
it keeps the top 10% of FineWeb2 documents per language, scored by a classifier on XLM-RoBERTa
embeddings trained to find "structured and knowledge-rich" text
([Messmer et al., 2025](https://arxiv.org/abs/2502.10361)); Italian: 21.2M documents, far more
than the ~1.2B tokens we need. Before switching, the same sampling and a short reading should
confirm the difference on Italian.

- Source decision: FineWeb2 `ita_Latn` is kept (see `notes/data_source_compare.md`).
- Filters to add in `prepare_data_ita.py`: to be defined in Phase 3 and checked against the
  documents read here.
