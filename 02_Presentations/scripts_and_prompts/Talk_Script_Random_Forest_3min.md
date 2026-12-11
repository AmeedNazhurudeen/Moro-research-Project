# Random Forest - 3 minute script (jury), spoken style

**Slide 1 - Random Forest (10 s)**
Okay, so the soil is gone. Everything left is a plant point. Now the question is: which of these points are stem, and which are leaf? To answer that, I used a random forest.

**Slide 2 - Stem or leaf (40 s)**
Think of a random forest as a big group of very simple decision makers. Each tree just asks a few yes-or-no questions about the shape around a point, and then votes: stem or leaf. Whatever most trees say wins, and how many agree tells us how confident we are.
It works in four steps. First, I marked stem and leaf points by hand in CloudCompare. Second, for every point I measure how line-like its neighbourhood is, that's the stem, and how flat it is, that's the leaf, at three sizes, plus its height in its column. Third, 500 trees vote. And fourth, I average those votes with the 96 nearest neighbours, so one odd point can't flip. If the winner has less than 55 percent, I just call the point unsure.
On the 29 June scan that gives about 8 percent stem, 89 percent leaf, and 2.5 percent unsure.

**Slide 3 - Features, data and labels (35 s)**
So what does the forest learn from? 151,152 points that I labelled by hand. That's around 12 percent of all the points in the five scans, and the rest get predicted. There are two classes, stem and leaf. Stem is the rare one, so in training I count it three times more.
Each point is described by 46 numbers: 14 shape measurements at three scales, and 4 column features. The column is the small vertical stack of points around the point, about 15 centimetres wide, and those features tell us things like how high it sits in that column and how far it is from the stem.

**Slide 4 - How good is the forest? (40 s)**
Here's the confusion matrix. 6,588 stem points found, 168 missed, 863 leaf points wrongly called stem, and 37,727 leaf points found. So when it says stem, it's right 88 percent of the time, and it finds 97.5 percent of the real stem.
I report two tests, and I want to be clear about the difference. On a random 30 percent of points, we get 86.5 percent stem overlap, but that's optimistic, because the test points sit right next to training points. The honest test holds out a whole growth stage the forest has never seen. There it's 70.4 percent for stem and 82 percent overall. That's the number I'd trust.

**Slide 5 - Tuning (30 s)**
I tried about 30 settings, always judged on that unseen growth stage. Round one got us to 62.6 percent. Round two, with the column features and a bit more smoothing, got us to 70.4. And one thing I learned: a bigger neighbourhood made the random test look great, 81 percent, but the unseen test dropped to 57. It was memorising, not learning. So I ignored it. As a bonus, two debris pieces stopped being counted as plants, so 21 plants became 19.

**Slide 6 - Full rows (15 s)**
And here it is on three dates: 21 June, 29 June, 11 July. Brown is stem, green is leaf. The stems are found along the whole row, and that's exactly what the next step, stem-guided plant segmentation, needs.

**If asked: why a random forest?** It works with a small amount of labelled data, trains in minutes without a GPU, and I can explain why it made a decision.
**If asked: limits?** I only have five labelled scans. The next gain is more labels where the leaf joins the stem.
