# Ten readings of Daughter

Exact C simulator · temperature 0.85 · 128 generated characters per sample · start marker ~ · seeds 8100–8109.

The original text retains internal start markers and incomplete endings. Pinyin uses pypinyin 0.55.0 dictionary readings with phrase context. Ambiguous characters, neutral tones and tone changes in performance may differ. Each line in the reading follows the generated punctuation or whitespace.

Run `./build/daughter --mode exact --seed 8100 --temperature 0.85 --length 128 "~"` and change the seed for each sample.

## What I hear in the readings

The clearest musical device is a refrain. In 8101, 我來，還在 (wǒ lái, hái zài)
holds the *ai* sound across three syllables as the tone changes. In 8104,
知音 (zhī yīn) returns like a chorus. In 8109, 誰知道呢，誰知道 (shuí zhī
dào ne, shuí zhī dào) shortens the second phrase by one syllable.
Elsewhere the repetition crowds out the development of the line.

I counted clauses ending in punctuation or whitespace and never compared
across a start marker. Unfinished fragments are printed but excluded.
For a control, I randomly reordered the completed endings within each
sample 10,000 times, keeping the comparison positions fixed. In the last
three rows I excluded pairs ending in the same written character in both
the observations and each shuffle.

| Measure | Observed | Shuffled mean |
|---|---:|---:|
| Same character at consecutive endings | 25 of 202 | 16.6 of 202 |
| Same final at consecutive endings | 10 of 177 (5.65%) | 4.48% |
| Same final two clauses apart | 7 of 137 (5.11%) | 4.86% |
| Same tone at consecutive endings | 30 of 177 (16.95%) | 16.21% |

A final is the part of a Mandarin syllable after its initial consonant.
I compared dictionary finals without tone, separating the written *i*
after z/c/s, after zh/ch/sh/r, and elsewhere. This is a narrow proxy
for rhyme. The middle 95% of shuffled adjacent final-match rates ran
from 2.12% to 7.30%. The observed rate sits inside that range.
These ten samples give little evidence of a regular end-rhyme scheme.
The readings are text analyses, with no recorded performance.

## Seed 8100

```text
  紅葉落，落，雙個。
多少年。

我說你的名字。~唱我的名字。 就見你的時候。~多美時，我也聽得見。 我說你的名字。我也是就是你的嗎？ 我唱。~唱給你的。~聞君。花落暖。我是。 我唱我眼啊我的。 你也來。 唱我的 唱我的 你是我的名字~星的。
唱我眼裏是
```

15 neighboring pairs · 2 repeated characters · 0 matching finals on distinct characters.

紅葉落，<br>
hóng yè luò

落，<br>
luò

雙個。<br>
shuāng gè

多少年。<br>
duō shǎo nián

我說你的名字。<br>
wǒ shuō nǐ de míng zì

**New segment**

唱我的名字。<br>
chàng wǒ de míng zì

就見你的時候。<br>
jiù jiàn nǐ de shí hòu

**New segment**

多美時，<br>
duō měi shí

我也聽得見。<br>
wǒ yě tīng dé jiàn

我說你的名字。<br>
wǒ shuō nǐ de míng zì

我也是就是你的嗎？<br>
wǒ yě shì jiù shì nǐ de ma

我唱。<br>
wǒ chàng

**New segment**

唱給你的。<br>
chàng gěi nǐ de

**New segment**

聞君。<br>
wén jūn

花落暖。<br>
huā luò nuǎn

我是。<br>
wǒ shì

我唱我眼啊我的。<br>
wǒ chàng wǒ yǎn a wǒ de

你也來。<br>
nǐ yě lái

唱我的<br>
chàng wǒ de

唱我的<br>
chàng wǒ de

你是我的名字<br>
nǐ shì wǒ de míng zì

**New segment**

星的。<br>
xīng de

唱我眼裏是<br>
chàng wǒ yǎn lǐ shì

## Seed 8101

```text
多年風來。我來去還是你的。我來。我來了。我來去了。我來，還在。我愛你來，你開了。我來。你還來嗎？我還來。我來了。你在這頭名字。你知道。我來了。我問起你的。我也知道你是我。我問起你的名字。我也愛你。我也來，我也來，你唱唱我，還來。我也唱給你。我愛了。我也愛你
```

25 neighboring pairs · 2 repeated characters · 3 matching finals on distinct characters.

多年風來。<br>
duō nián fēng lái

我來去還是你的。<br>
wǒ lái qù hái shì nǐ de

我來。<br>
wǒ lái

我來了。<br>
wǒ lái le

我來去了。<br>
wǒ lái qù le

我來，<br>
wǒ lái

還在。<br>
hái zài

我愛你來，<br>
wǒ ài nǐ lái

你開了。<br>
nǐ kāi le

我來。<br>
wǒ lái

你還來嗎？<br>
nǐ hái lái ma

我還來。<br>
wǒ hái lái

我來了。<br>
wǒ lái le

你在這頭名字。<br>
nǐ zài zhè tóu míng zì

你知道。<br>
nǐ zhī dào

我來了。<br>
wǒ lái le

我問起你的。<br>
wǒ wèn qǐ nǐ de

我也知道你是我。<br>
wǒ yě zhī dào nǐ shì wǒ

我問起你的名字。<br>
wǒ wèn qǐ nǐ de míng zì

我也愛你。<br>
wǒ yě ài nǐ

我也來，<br>
wǒ yě lái

我也來，<br>
wǒ yě lái

你唱唱我，<br>
nǐ chàng chàng wǒ

還來。<br>
hái lái

我也唱給你。<br>
wǒ yě chàng gěi nǐ

我愛了。<br>
wǒ ài le

我也愛你<br>
wǒ yě ài nǐ

## Seed 8102

```text
明月，帶訴我身上的名字，帶帶訴我~心似君，已到我身上。身上。我愛你。~昨天。~君知君。 昨天。 君知我~愛如君~聲。願意。~我也這一分。~煙如故。我也來。 我還在。 還聽見你。~歲月，昨日何晚，遠如故，昨日不憶~故愛君前，春來，遠知。~故月影。~昨天前。歲
```

13 neighboring pairs · 1 repeated characters · 1 matching finals on distinct characters.

明月，<br>
míng yuè

帶訴我身上的名字，<br>
dài sù wǒ shēn shàng de míng zì

帶帶訴我<br>
dài dài sù wǒ

**New segment**

心似君，<br>
xīn shì jūn

已到我身上。<br>
yǐ dào wǒ shēn shàng

身上。<br>
shēn shàng

我愛你。<br>
wǒ ài nǐ

**New segment**

昨天。<br>
zuó tiān

**New segment**

君知君。<br>
jūn zhī jūn

昨天。<br>
zuó tiān

君知我<br>
jūn zhī wǒ

**New segment**

愛如君<br>
ài rú jūn

**New segment**

聲。<br>
shēng

願意。<br>
yuàn yì

**New segment**

我也這一分。<br>
wǒ yě zhè yī fēn

**New segment**

煙如故。<br>
yān rú gù

我也來。<br>
wǒ yě lái

我還在。<br>
wǒ hái zài

還聽見你。<br>
hái tīng jiàn nǐ

**New segment**

歲月，<br>
suì yuè

昨日何晚，<br>
zuó rì hé wǎn

遠如故，<br>
yuǎn rú gù

昨日不憶<br>
zuó rì bù yì

**New segment**

故愛君前，<br>
gù ài jūn qián

春來，<br>
chūn lái

遠知。<br>
yuǎn zhī

**New segment**

故月影。<br>
gù yuè yǐng

**New segment**

昨天前。<br>
zuó tiān qián

歲<br>
suì

## Seed 8103

```text
哪裏有人說好時。你知道好了。你聽。~歲月。月兒好多年。~我也說。亮嗎？每年都沒有。~相有？我的衣。一年每年。這沒裏？每年。這一年。總是今日。年春來了。每月是今年。每年一年？年年都是你。~來年的花。你。你。只這一年。我的名字。我聽你的名字。你的
了。我愛。你
```

23 neighboring pairs · 4 repeated characters · 1 matching finals on distinct characters.

哪裏有人說好時。<br>
nǎ lǐ yǒu rén shuō hǎo shí

你知道好了。<br>
nǐ zhī dào hǎo le

你聽。<br>
nǐ tīng

**New segment**

歲月。<br>
suì yuè

月兒好多年。<br>
yuè ér hǎo duō nián

**New segment**

我也說。<br>
wǒ yě shuō

亮嗎？<br>
liàng ma

每年都沒有。<br>
měi nián dōu méi yǒu

**New segment**

相有？<br>
xiāng yǒu

我的衣。<br>
wǒ de yī

一年每年。<br>
yī nián měi nián

這沒裏？<br>
zhè méi lǐ

每年。<br>
měi nián

這一年。<br>
zhè yī nián

總是今日。<br>
zǒng shì jīn rì

年春來了。<br>
nián chūn lái le

每月是今年。<br>
měi yuè shì jīn nián

每年一年？<br>
měi nián yī nián

年年都是你。<br>
nián nián dōu shì nǐ

**New segment**

來年的花。<br>
lái nián de huā

你。<br>
nǐ

你。<br>
nǐ

只這一年。<br>
zhǐ zhè yī nián

我的名字。<br>
wǒ de míng zì

我聽你的名字。<br>
wǒ tīng nǐ de míng zì

你的<br>
nǐ de

了。<br>
le

我愛。<br>
wǒ ài

你<br>
nǐ

## Seed 8104

```text
月。我也有。~愛你。~知音。 知音。~月。知我也。你的名字。我也。我的。我的月。我也有。~月兒。 我也有一生。~耳中點。~月兒。十音。一聲我有一生。知音。
知音。~衣。月。還在。
知音。愛你之。~知音。月。~愛。聽你的 來。~我有名字。我曾愛。我的聲。~知
```

22 neighboring pairs · 2 repeated characters · 0 matching finals on distinct characters.

月。<br>
yuè

我也有。<br>
wǒ yě yǒu

**New segment**

愛你。<br>
ài nǐ

**New segment**

知音。<br>
zhī yīn

知音。<br>
zhī yīn

**New segment**

月。<br>
yuè

知我也。<br>
zhī wǒ yě

你的名字。<br>
nǐ de míng zì

我也。<br>
wǒ yě

我的。<br>
wǒ de

我的月。<br>
wǒ de yuè

我也有。<br>
wǒ yě yǒu

**New segment**

月兒。<br>
yuè ér

我也有一生。<br>
wǒ yě yǒu yī shēng

**New segment**

耳中點。<br>
ěr zhōng diǎn

**New segment**

月兒。<br>
yuè ér

十音。<br>
shí yīn

一聲我有一生。<br>
yī shēng wǒ yǒu yī shēng

知音。<br>
zhī yīn

知音。<br>
zhī yīn

**New segment**

衣。<br>
yī

月。<br>
yuè

還在。<br>
hái zài

知音。<br>
zhī yīn

愛你之。<br>
ài nǐ zhī

**New segment**

知音。<br>
zhī yīn

月。<br>
yuè

**New segment**

愛。<br>
ài

聽你的<br>
tīng nǐ de

來。<br>
lái

**New segment**

我有名字。<br>
wǒ yǒu míng zì

我曾愛。<br>
wǒ céng ài

我的聲。<br>
wǒ de shēng

**New segment**

知<br>
zhī

## Seed 8105

```text
愛人你曾說說的時候。~早晚晚。
有我的。
我又說一生。
你。~月亮，一點。曾是月來，來時來，
又見了，
以前。
我是。
一年如初。
你說我也見了。
愛你，月兒。
我說來了，我都是我的名字。
是你的名字。
你是你的。
來了。
來了。
你說我也要了。
說。
來
```

21 neighboring pairs · 4 repeated characters · 1 matching finals on distinct characters.

愛人你曾說說的時候。<br>
ài rén nǐ céng shuō shuō de shí hòu

**New segment**

早晚晚。<br>
zǎo wǎn wǎn

有我的。<br>
yǒu wǒ de

我又說一生。<br>
wǒ yòu shuō yī shēng

你。<br>
nǐ

**New segment**

月亮，<br>
yuè liàng

一點。<br>
yī diǎn

曾是月來，<br>
céng shì yuè lái

來時來，<br>
lái shí lái

又見了，<br>
yòu jiàn le

以前。<br>
yǐ qián

我是。<br>
wǒ shì

一年如初。<br>
yī nián rú chū

你說我也見了。<br>
nǐ shuō wǒ yě jiàn le

愛你，<br>
ài nǐ

月兒。<br>
yuè ér

我說來了，<br>
wǒ shuō lái le

我都是我的名字。<br>
wǒ dōu shì wǒ de míng zì

是你的名字。<br>
shì nǐ de míng zì

你是你的。<br>
nǐ shì nǐ de

來了。<br>
lái le

來了。<br>
lái le

你說我也要了。<br>
nǐ shuō wǒ yě yào le

說。<br>
shuō

來<br>
lái

## Seed 8106

```text
~同一聲。我亦知。~愛在一答。好愛。~我問你們。我亦知。~你，你，我問你時。也愛你。~愛你。~同流你。 同。 我很多年。 愛你。 愛你。記得嗎？啊！我忘了愛你。~忘年~給你。忘年。~而。同答你。而忘我夢你。給我。愛我。~春來之多。春花來。同答。同答。聲聲的
```

21 neighboring pairs · 5 repeated characters · 1 matching finals on distinct characters.

同一聲。<br>
tóng yī shēng

我亦知。<br>
wǒ yì zhī

**New segment**

愛在一答。<br>
ài zài yī dá

好愛。<br>
hǎo ài

**New segment**

我問你們。<br>
wǒ wèn nǐ men

我亦知。<br>
wǒ yì zhī

**New segment**

你，<br>
nǐ

你，<br>
nǐ

我問你時。<br>
wǒ wèn nǐ shí

也愛你。<br>
yě ài nǐ

**New segment**

愛你。<br>
ài nǐ

**New segment**

同流你。<br>
tóng liú nǐ

同。<br>
tóng

我很多年。<br>
wǒ hěn duō nián

愛你。<br>
ài nǐ

愛你。<br>
ài nǐ

記得嗎？<br>
jì dé ma

啊！<br>
a

我忘了愛你。<br>
wǒ wàng le ài nǐ

**New segment**

忘年<br>
wàng nián

**New segment**

給你。<br>
gěi nǐ

忘年。<br>
wàng nián

**New segment**

而。<br>
ér

同答你。<br>
tóng dá nǐ

而忘我夢你。<br>
ér wàng wǒ mèng nǐ

給我。<br>
gěi wǒ

愛我。<br>
ài wǒ

**New segment**

春來之多。<br>
chūn lái zhī duō

春花來。<br>
chūn huā lái

同答。<br>
tóng dá

同答。<br>
tóng dá

聲聲的<br>
shēng shēng de

## Seed 8107

```text
 一點的聲音。~我可夢。你的歲月。你說不完的。音了。我也。你說我等你等你。我說我來。我不知道你不知道你的歲月。~我還知道。我還愛你。我還記得了嗎？我還記得。我也聽。我愛你。~我也知道。~君也知道。我的名字。~來了。我還記得。你的月兒。我也愛。你也愛我。愛你
```

17 neighboring pairs · 0 repeated characters · 2 matching finals on distinct characters.

一點的聲音。<br>
yī diǎn de shēng yīn

**New segment**

我可夢。<br>
wǒ kě mèng

你的歲月。<br>
nǐ de suì yuè

你說不完的。<br>
nǐ shuō bù wán de

音了。<br>
yīn le

我也。<br>
wǒ yě

你說我等你等你。<br>
nǐ shuō wǒ děng nǐ děng nǐ

我說我來。<br>
wǒ shuō wǒ lái

我不知道你不知道你的歲月。<br>
wǒ bù zhī dào nǐ bù zhī dào nǐ de suì yuè

**New segment**

我還知道。<br>
wǒ hái zhī dào

我還愛你。<br>
wǒ hái ài nǐ

我還記得了嗎？<br>
wǒ hái jì dé le ma

我還記得。<br>
wǒ hái jì dé

我也聽。<br>
wǒ yě tīng

我愛你。<br>
wǒ ài nǐ

**New segment**

我也知道。<br>
wǒ yě zhī dào

**New segment**

君也知道。<br>
jūn yě zhī dào

我的名字。<br>
wǒ de míng zì

**New segment**

來了。<br>
lái le

我還記得。<br>
wǒ hái jì dé

你的月兒。<br>
nǐ de yuè ér

我也愛。<br>
wǒ yě ài

你也愛我。<br>
nǐ yě ài wǒ

愛你<br>
ài nǐ

## Seed 8108

```text
等你聽了。等了。等。多年來。愛你。~聲。一年何處？
忘。~女兒紅。我的花。知問。知音。~來不知。月。歲。~去年歌。
玉。
年去年的年年。~玉名字。暖。~玉歲，又忘。
昨天，明夜明月。~明年的。我的名字。我的名字。
我也愛你。我愛你。~你的年年。我來年的。

```

22 neighboring pairs · 3 repeated characters · 0 matching finals on distinct characters.

等你聽了。<br>
děng nǐ tīng le

等了。<br>
děng le

等。<br>
děng

多年來。<br>
duō nián lái

愛你。<br>
ài nǐ

**New segment**

聲。<br>
shēng

一年何處？<br>
yī nián hé chù

忘。<br>
wàng

**New segment**

女兒紅。<br>
nǚ ér hóng

我的花。<br>
wǒ de huā

知問。<br>
zhī wèn

知音。<br>
zhī yīn

**New segment**

來不知。<br>
lái bù zhī

月。<br>
yuè

歲。<br>
suì

**New segment**

去年歌。<br>
qù nián gē

玉。<br>
yù

年去年的年年。<br>
nián qù nián de nián nián

**New segment**

玉名字。<br>
yù míng zì

暖。<br>
nuǎn

**New segment**

玉歲，<br>
yù suì

又忘。<br>
yòu wàng

昨天，<br>
zuó tiān

明夜明月。<br>
míng yè míng yuè

**New segment**

明年的。<br>
míng nián de

我的名字。<br>
wǒ de míng zì

我的名字。<br>
wǒ de míng zì

我也愛你。<br>
wǒ yě ài nǐ

我愛你。<br>
wǒ ài nǐ

**New segment**

你的年年。<br>
nǐ de nián nián

我來年的。<br>
wǒ lái nián de

## Seed 8109

```text
今日有一。花開了。~你又問花年歲也。月兒。誰知道呢，誰知道。你的她。你說說。我愛你。誰知道。你的名字，我的名字我還在呢。月兒，還在。你也愛你。我愛你。我記得我的。我也愛你。我也聽見了。我也愛你。我的。我也愛你。我又愛你。我也歌來得及。我流螢我還在。我也愛你
```

23 neighboring pairs · 2 repeated characters · 1 matching finals on distinct characters.

今日有一。<br>
jīn rì yǒu yī

花開了。<br>
huā kāi le

**New segment**

你又問花年歲也。<br>
nǐ yòu wèn huā nián suì yě

月兒。<br>
yuè ér

誰知道呢，<br>
shuí zhī dào ne

誰知道。<br>
shuí zhī dào

你的她。<br>
nǐ de tā

你說說。<br>
nǐ shuō shuō

我愛你。<br>
wǒ ài nǐ

誰知道。<br>
shuí zhī dào

你的名字，<br>
nǐ de míng zì

我的名字我還在呢。<br>
wǒ de míng zì wǒ hái zài ne

月兒，<br>
yuè ér

還在。<br>
hái zài

你也愛你。<br>
nǐ yě ài nǐ

我愛你。<br>
wǒ ài nǐ

我記得我的。<br>
wǒ jì dé wǒ de

我也愛你。<br>
wǒ yě ài nǐ

我也聽見了。<br>
wǒ yě tīng jiàn le

我也愛你。<br>
wǒ yě ài nǐ

我的。<br>
wǒ de

我也愛你。<br>
wǒ yě ài nǐ

我又愛你。<br>
wǒ yòu ài nǐ

我也歌來得及。<br>
wǒ yě gē lái dé jí

我流螢我還在。<br>
wǒ liú yíng wǒ hái zài

我也愛你<br>
wǒ yě ài nǐ
