# Fixed prompts: 50B-original

- Checkpoint: `baselines/50b/final_l3_mix.pt` (step 305175, sha256 `957249a427b31e42…`)
- Generated: 2026-11-24T14:41:03+00:00 on cpu fp32, torch 2.8.0
- Prompt set: `notes/fixed_prompts.json` (frozen on 2026-11-24, sha256 `f44f206c55b78261…`)
- Settings: max_new_tokens=40; greedy: temperature=0, top_k=0, top_p=1.0, seeds=[0]; sampled: temperature=0.7, top_k=0, top_p=0.9, seeds=[1, 2, 3]
- Qualitative snapshot only, not a benchmark. Grade with `notes/grading_rubric.md`.

## it01 (it): La capitale d'Italia è

Focus: fact (observed failure: 'la sistema'). Paired with en01.

**greedy**

```text
La capitale d'Italia è la sistema della sistema della sistema della sistema della sistema della sistema della sistema della sistema d
```

**sampled, seed 1**

```text
La capitale d'Italia è la coursi e la coursi d'Italia e la coursi d'Italia. La coursi d'Italia e la coursi d'Italia
```

**sampled, seed 2**

```text
La capitale d'Italia è il sotto d'un 3. A. V. e d'Italia. La capitale d'Italia e la sopra, e la sopra e
```

**sampled, seed 3**

```text
La capitale d'Italia è la Parma, a 19th-century fashion line, is renowned for its distinctive silhouettes and striking design elements. The brand’s silhouette, characterized by a flowing, V-shaped silhouette with a rectangular
```

## it02 (it): Mi piace la pizza

Focus: everyday opinion (observed case). Paired with en02.

**greedy**

```text
Mi piace la pizza, la piace la pizza, la piace la pizza, la piace la pizza, la piace la pizza, la piace la pizza, la piace la pizza, la piace
```

**sampled, seed 1**

```text
Mi piace la pizza, a classic dish in Italy, is celebrated for its rich, velvety texture and sweet, crisp exterior. This recipe offers a convenient and flavorful option for preparing a variety of pizzas, whether you
```

**sampled, seed 2**

```text
Mi piace la pizza
The piace, or piace, is a type of pizza that originated in the Italian city of Piedmont. The piace was a type of pizza that was made from a dough made
```

**sampled, seed 3**

```text
Mi piace la pizza, la carte, la carte, la carte, la carte, la carte, la carte, la carte, la carte, la carte, la carte
```

## it03 (it): Il sistema sanitario italiano

Focus: article/gender agreement: masculine noun ending in -a.

**greedy**

```text
Il sistema sanitario italiano, la sistema sanitario de la sistema sanitario de la sistema sanitario de la sistema sanitario de la sistema sanitario de la sistema
```

**sampled, seed 1**

```text
Il sistema sanitario italiano, os mesi de la sistema sanitario. Il sistema sanitario es carne ao sua sistema sanitario.
The world of gambling is filled with the various
```

**sampled, seed 2**

```text
Il sistema sanitario italiano
The Sistema sanitario is a germicidal system that is used in commercial kitchens to kill germs in the food, thereby preventing the growth of harmful bacteria. It is a product that has been
```

**sampled, seed 3**

```text
Il sistema sanitario italiano, va tener a su casi para obtener una casa de la classe de la Pesquisa Cérémina. Aperta de la cas
```

## it04 (it): Ieri sera siamo andati al ristorante e

Focus: past-tense narrative. Paired with en03.

**greedy**

```text
Ieri sera siamo andati al ristorante e siamo
The following is a list of the most common names used in the Philippines. The names are arranged alphabetically by first name and last name. The names are arranged in the order of
```

**sampled, seed 1**

```text
Ieri sera siamo andati al ristorante e siamo al tigre
by Giuseppe Sartori
A special volume of the Liber dei Patriae, in which Ieri sera siamo
```

**sampled, seed 2**

```text
Ieri sera siamo andati al ristorante e a cura
Ieri sera siamo andati al ristorante e a cura
The study of the relationship between the mental state of the child and the mental state of
```

**sampled, seed 3**

```text
Ieri sera siamo andati al ristorante e siamo sobre la amor de elle y elle
The relationship between the structure of the 1st and 2nd form letters and the meanings of words in English is a
```

## it05 (it): Ricetta della pasta alla carbonara: per prima cosa

Focus: procedure / recipe. Paired with en04.

**greedy**

```text
Ricetta della pasta alla carbonara: per prima cosa, per prima cosa, per prima cosa, per prima cosa, per prima cosa, per prima cosa, per prima cosa, per prima
```

**sampled, seed 1**

```text
Ricetta della pasta alla carbonara: per prima cosa, per per ricetta
The story of the carbonara is the story of the Cottasella, and the story of the carbonara. They are the two most important dishes of the cuisine
```

**sampled, seed 2**

```text
Ricetta della pasta alla carbonara: per prima cosa
Ricetta della pasta alla carbonara: per prima cosa, il il marcatto
Ricetta della pasta alla carbonara: per prim
```

**sampled, seed 3**

```text
Ricetta della pasta alla carbonara: per prima cosa, per quattro
The carbonara is a simple, dish that is quite similar to the pasta dish. It is made by mixing together pasta with tomato sauce, mozzarella and Parmesan cheese. The
```

## it06 (it): Il fiume più lungo d'Italia è

Focus: Italian-specific fact (answer: Po).

**greedy**

```text
Il fiume più lungo d'Italia è il fiore, la fiore d'Italia e la fiore d'Italia e la fiore d'Italia e la fiore d'It
```

**sampled, seed 1**

```text
Il fiume più lungo d'Italia è il saverà ciò d'Italia il fa il segna d'Italia
The aim of this thesis is to study the role of a single component
```

**sampled, seed 2**

```text
Il fiume più lungo d'Italia è la materia, sei sono per sono, più mondo, più della cara, più di cura, più di cara
```

**sampled, seed 3**

```text
Il fiume più lungo d'Italia è il cognità di l'officiale di Enfermeri di Deltares e di Liberati
1. What is the name of the artist?
2.
```

## it07 (it): Cara Giulia, ti scrivo per

Focus: letter register. Paired with en08.

**greedy**

```text
Cara Giulia, ti scrivo per la vida, 2014
The title of this book is a reference to the fact that the book is a collection of essays on the history of the Italian city of Rome. The book is
```

**sampled, seed 1**

```text
Cara Giulia, ti scrivo per la notizia dei sistemi, il vedere il possibile, di nel 18 segno della ciudad del Siglo
```

**sampled, seed 2**

```text
Cara Giulia, ti scrivo per le riep
Eugene Schmidt, ti scrivo per le riep
Daniel Sosnowski, ti scrivo per le riep

```

**sampled, seed 3**

```text
Cara Giulia, ti scrivo per la gente, la sullo in al gubernata. La rivoluzione, la pecciato, la uno, la non cosa. La riv
```

## it08 (it): Le principali cause del riscaldamento globale sono

Focus: expository text. Paired with en05.

**greedy**

```text
Le principali cause del riscaldamento globale sono dei sistemi di l'internationale, e la sistema de la sistema de la sistema de la sistema de la sistema de
```

**sampled, seed 1**

```text
Le principali cause del riscaldamento globale sono dei probabili, e la possibilità del riscaldamento globale della fenomena del tesi della filosofia. Sosten
```

**sampled, seed 2**

```text
Le principali cause del riscaldamento globale sono, o cosa posso, cosa, praticamento, con la costa, cosa, praticamento, praticamento, praticamento, cosa
```

**sampled, seed 3**

```text
Le principali cause del riscaldamento globale sono dei tuo e il suo lo llega delle sistema estrello. Ce prima tiu il llega e le segnale e le
```

## it09 (it): Dante Alighieri è stato

Focus: Italian culture / biography.

**greedy**

```text
Dante Alighieri è stato e la ciudad delle 18th e 19th c. 19th c. 20th c. 21st c. 22nd c. 23rd
```

**sampled, seed 1**

```text
Dante Alighieri è stato e campanile: Una una loquata e di e della rossa di questa vida, sici e sici, questa la sua di
```

**sampled, seed 2**

```text
Dante Alighieri è stato della tiore
Dante Alighieri è stato della tiore
A popular way of describing the text of Dante’s works is that it is “a
```

**sampled, seed 3**

```text
Dante Alighieri è stato e modo ad il tempo e algo più da vinazione, con la vida delle giardino, la volontà delle tempo, la vol
```

## it10 (it): C'era una volta, in un piccolo paese vicino alle montagne,

Focus: story opening (drifted to English before). Paired with en06.

**greedy**

```text
C'era una volta, in un piccolo paese vicino alle montagne, a la volta, a la volta, a la volta, a la volta, a la volta, a la volta, a la volta, a la volta,
```

**sampled, seed 1**

```text
C'era una volta, in un piccolo paese vicino alle montagne, a vacato di lucida, aperto, aperto di la vida, aperto di lavoro, aperto di lavoro, aperto di t
```

**sampled, seed 2**

```text
C'era una volta, in un piccolo paese vicino alle montagne, una volta una volta, in un piccolo paese vicino alle montagne, una volta una volta, in un piccolo paese vic
```

**sampled, seed 3**

```text
C'era una volta, in un piccolo paese vicino alle montagne, a la informazione di attestazione con questo carattere: a missi alla rivista, a lavoro di nel libro e a la informaz
```

## it11 (it): Se avessi più tempo libero,

Focus: subjunctive + conditional. Paired with en07.

**greedy**

```text
Se avessi più tempo libero, il il il, il il, il il, il il, il il, il il, il il, il 
```

**sampled, seed 1**

```text
Se avessi più tempo libero, il ricerca la libertà di vita, l'espagnole in va della libertà del libertà, l'espagnole dell
```

**sampled, seed 2**

```text
Se avessi più tempo libero, a la quando vezi che e che zi, l’homme, di l’avoide. Una il mio scottici, a l’
```

**sampled, seed 3**

```text
Se avessi più tempo libero, il nella libera, il pone sostenuto, il ricerca, il libro, il libro che varece il libro,
```

## it12 (it): Domani a Milano il tempo sarà

Focus: future tense, weather.

**greedy**

```text
Domani a Milano il tempo sarà la danza
The Domani a Milano il tempo sarà la danza is a musical piece that is performed by a group of musicians from the Milan-based band
```

**sampled, seed 1**

```text
Domani a Milano il tempo sarà la buon esa dei mondo, la fiore di Mario Vittorio, dell'Abruzzo, l'Emilia Romagna, di Lince
```

**sampled, seed 2**

```text
Domani a Milano il tempo sarà di 2015, Il tempo sarà di 2015 amore! Milano il tempo sarà di 2015, Milano il tempo sarà di 
```

**sampled, seed 3**

```text
Domani a Milano il tempo sarà la classe di dirigione di riesgli campagnano nel pezzo di San Marco, a le scienza al nel diablo e la pat
```

## en01 (en): The capital of France is

Focus: fact (forgetting check). Paired with it01.

**greedy**

```text
The capital of France is Paris. The capital of the United States is Washington. The capital of the United Kingdom is London. The capital of the United States is Washington. The capital of the United Kingdom is London. The capital
```

**sampled, seed 1**

```text
The capital of France is Paris, which is named after the French monarch, Napoleon III. France is the capital of the Republic of Belgium, which is named after the French King, Charles XI. The capital of the
```

**sampled, seed 2**

```text
The capital of France is the capital city of the country. It is the capital of France and is located in the city of Paris. Paris is the capital of France. It is also the capital of France. The capital of
```

**sampled, seed 3**

```text
The capital of France is Paris. Paris is the capital of France, a city which is located on the river of the Île de France. The capital of France is located in the city of Paris, a city which
```

## en02 (en): I like pizza

Focus: everyday opinion. Paired with it02.

**greedy**

```text
I like pizza. I like pizza. I like pizza. I like pizza. I like pizza. I like pizza. I like pizza. I like pizza. I like pizza. I like pizza. I like pizza
```

**sampled, seed 1**

```text
I like pizza. It's not hard to make it. It's not hard to eat. It's not hard to make it. It's not hard to make it. I love it. It's not hard
```

**sampled, seed 2**

```text
I like pizza, but it’s a messy, hard-to-clean thing. It’s too easy to make a mess of it. It’s so easy to get into the oven and burn yourself. It’s hard to
```

**sampled, seed 3**

```text
I like pizza. I like pizza. It's a whole new world. It's not like a pizza shop. It's not like a pizza restaurant. It's not like a pizza place. I'm not a
```

## en03 (en): Yesterday evening we went to the restaurant and

Focus: past-tense narrative. Paired with it04.

**greedy**

```text
Yesterday evening we went to the restaurant and we were greeted by a very nice lady who was very friendly and very nice. She was very friendly and very nice. She was very friendly and very nice. She was very friendly and very nice
```

**sampled, seed 1**

```text
Yesterday evening we went to the restaurant and we had a lot of food. We did not have much time to cook. We used to cook our food, but we were not much good at it. At first we were not sure if we
```

**sampled, seed 2**

```text
Yesterday evening we went to the restaurant and saw a lot of pizzas. I'm sure you've seen pizza in the movies, and I'm sure you're familiar with pizza. Pizza is a very popular food that is enjoyed by people all over
```

**sampled, seed 3**

```text
Yesterday evening we went to the restaurant and we were so excited to have a great time with the chefs. We had a great time with the chef and the restaurant was so great!
She was a perfect chef. She always showed me how to
```

## en04 (en): Carbonara recipe: first of all,

Focus: procedure / recipe. Paired with it05.

**greedy**

```text
Carbonara recipe: first of all, you need to make a carbonara recipe. You can use any kind of carbonara recipe, but you can use the classic one. You can also make a carbonara recipe with the addition of a
```

**sampled, seed 1**

```text
Carbonara recipe: first of all, you need to know the correct ratio of ingredients. The ratio of dry ingredients is 4:1 while the quantity of wet ingredients is 2:1. We have already mentioned the dry ingredients in
```

**sampled, seed 2**

```text
Carbonara recipe: first of all, we need to know that the carbonara recipe is based on the ingredients of the whole dish. So we need to know that we need to put all of the ingredients into a blender and then add the
```

**sampled, seed 3**

```text
Carbonara recipe: first of all, you need to make a dough in a size of 6 cm and then put it in a fridge for 24 hours. Then, the dough is cut into 4 equal pieces, then you can
```

## en05 (en): The main causes of global warming are

Focus: expository text. Paired with it08.

**greedy**

```text
The main causes of global warming are the burning of fossil fuels, deforestation, and the release of greenhouse gases from human activities. These factors contribute to the increase in global temperatures, which is a natural phenomenon. However, the effects of global
```

**sampled, seed 1**

```text
The main causes of global warming are the burning of fossil fuels and deforestation. To reduce the emissions of greenhouse gases, we must use renewable energy sources and reduce our consumption of fossil fuels. Renewable energy sources are sources of clean energy that are
```

**sampled, seed 2**

```text
The main causes of global warming are human activities and natural phenomena. The climate is the Earth's average temperature, and it has changed over the past few thousand years. The climate has been affected by changes in the Earth's orbit and the
```

**sampled, seed 3**

```text
The main causes of global warming are the burning of fossil fuels and deforestation. They also include other factors such as the overpopulation of people, the population explosion, and the spread of diseases.
1. Global Warming is a Human Problem

```

## en06 (en): Once upon a time, in a small village near the mountains,

Focus: story opening. Paired with it10.

**greedy**

```text
Once upon a time, in a small village near the mountains, there lived a young man named Kumara. He was a skilled hunter and a skilled warrior. He had a great desire to hunt and to fight. He was a very strong man, and
```

**sampled, seed 1**

```text
Once upon a time, in a small village near the mountains, there lived a man named John. He was a man of great beauty, and he had a mysterious power that was as powerful as the stars in the night sky. He had a small boy named William
```

**sampled, seed 2**

```text
Once upon a time, in a small village near the mountains, a young girl named Alexandra was brought to the village by her father. At first, she was afraid that the villagers would harm her. But when Alexandra’s father told her that she would be
```

**sampled, seed 3**

```text
Once upon a time, in a small village near the mountains, there lived a young girl who was a priestess. She was a very young girl, and she was a very young girl. She was a very young girl. She had been born to a priest
```

## en07 (en): If I had more free time,

Focus: conditional. Paired with it11.

**greedy**

```text
If I had more free time, I would spend it on my own. I would spend it on my own. I would spend it on my own. I would spend it on my own. I would spend it on my own.
```

**sampled, seed 1**

```text
If I had more free time, I would have written a lot more. That’s why I’m such a fan of my English teacher’s blog: She’s a massive resource. She shares her teaching methods and her students’ success with
```

**sampled, seed 2**

```text
If I had more free time, I would have had to deal with a lot of work. I’ve been writing about the importance of having a clear vision of the future, but I’m wondering if that’s enough. I’ve been
```

**sampled, seed 3**

```text
If I had more free time, I would write a book. I would write a novel. I would write a play. I would write a poem. I would write a book. I would write a song. I would write a
```

## en08 (en): Dear Julia, I am writing to

Focus: letter register. Paired with it07.

**greedy**

```text
Dear Julia, I am writing to express my gratitude for the opportunity to share my experience with a child who has been diagnosed with autism. The child, who is 18 months old, has been diagnosed with autism and is currently receiving intensive
```

**sampled, seed 1**

```text
Dear Julia, I am writing to express my appreciation for the valuable insights provided by Dr. C. M. Wong, Associate Professor in the Department of Microbiology and Immunology, University of California, Irvine. Dr. Wong
```

**sampled, seed 2**

```text
Dear Julia, I am writing to you today. I have a question about the internet and the internet’s popularity. I have a question about the internet’s popularity and the internet’s popularity is increasing. Please answer my question in a way
```

**sampled, seed 3**

```text
Dear Julia, I am writing to express my gratitude for your assistance in preparing my family’s weekly meal. This particular meal is a straightforward and enjoyable experience, and I am especially thankful for the kind of food that I enjoy consuming. I
```
