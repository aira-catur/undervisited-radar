// Undervisited Radar — Phase 3 (final): two-view k-NN archetype ensemble.
// View A: level + trajectory + staying power. View B: pure growth dynamics.
// Each view takes the distance-weighted breakout share among the K=25 nearest
// of 520 reference games (all 68 practice breakouts + every 5th other eligible
// game); 12 features quantized to 1/6-sigma steps, one char each, the table
// sorted by vector so it compresses small. Views are rank-normalized and
// averaged. Week kind from the platform-wide median growth: <0.91 nothing
// broke out (empty list), <1.06 quiet (3 picks), <1.30 normal (6), else
// viral (10). Leave-one-week-out on the 12 practice snapshots, official
// checker: mean 0.683, 12/12 weeks passed.
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const MU = [0.4984,0.4998,0.5,0.5,0.4998,8.0603,1.0811,1.5805,2.2799,4.7275,1.4755,0.1235];
const SD = [0.2918,0.2903,0.2902,0.2902,0.2904,1.315,1.9313,2.1049,2.6282,1.571,2.4219,0.2043];
const BI = [0,1,2,3,4,5,6,7,8,9];
const GI = [1,10,6,11,2,9,0,8,7];
const AL = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ';
const REF =
'eghgegklydkk0ehgjefkkyclk0ehgoflkkxdkk0ehioeklkzbkk0ehiqelklydjj0eihlehklzckk0eihmeikkydkk0eihsekkkzbkk0eiilfmlkxcll0eiinekkkzckk0eiipemllycll0eijkenlkxdkk0ejjmfflkyckk0ejkoeillycll0ekjgeblkybll0ekjmegkkyckk0ekkwefkkzckk0ellpejklyckk0elnyejlkzbkk0emkeefklydkk0emmke6lkxbll0enlfeilkybll0enlwehljzall0enmeeelkxcll0eonfeilkydlk0eppfeelkxdll0essee4mkvbon0fhgogokkwekk0fhgsfmkkxekk0fhhxipkkvhkk0fhhyfgklyfjj0fihogmlkwell0fjiignkkxekk0fjiwfkkkyekj0fkhughklydkk0fkkufjlkxdkk0flkufjkkxdkk0fllwffklxfkk0fmlffolkwell0fmmpfllkwell0fmmufmmlvell0fnntfjlkxekk0fnoxgjlkwekk0fokqfokkwhlk0fomifgkkydkk0fpooehlkydll0gghkgmlkvhkk0gghohmklxfjj0ghhihrlkvglk0ghhmhpkkwgkk0ghhpgkklxfjj0ghixhnlkvhll0ghjkhnllwgkk0gihngpklxfkk0gihqhrkkwgkj0gkhwg8llwell0gkjlgclkwfll0gkjsimllugll0gkjyholkvhll0gkkxhlklwgkk0gklhgplkvhkk0gljsgllkwglk0glmuflklxfkk0gmkvgbklxgkk0gnlrggklwgkk0gnlvgjklwgkk0gqppgpllvgkl0hghmjrlkujkk0hiilijlkvgkk0hiirijkkvhkj0hiivjmklujkk0hjkihollvhkl0hjlthqlkwgkk0hkkihflluhll0hmkeihlltill0hmlfholkuhll0hmlshglluhll0honxhglkvgll0hqpehplkuhll0hqsnfamkpgnp0ieeslmjkvijj0ieetonhmukgg0iffslnjlukji0iggjkmklvjjj0iggpkqklvjjj0iggylmjlviii0ihirislkuill0ihixktkltkkk0iihtjslltkll0ikkkirlktill0iklriukkujkk0ilkxinkkukkk0illhiplktill0imkwkslktill0immljrlkujkk0innsjplksjmm0inokislktill0iomtjukktkkk0ionkiqlltjkk0ioopiqmlsjmm0irqwkimlrjmm0itsijxllqkmm0jeesnpjlulii0jeevmojluljj0jefvmnjmvkii0jgggkhlktjkk0jggsltklulij0jhhgkkklukjj0jhhhlqlkslkl0jiilkokkukkk0jkjijulktjlk0jkjqkpkktkkk0jllplqlkskll0jmlskplltkkk0jqpwjgmlqkmm0jqrqifmlnlmo0jrrukimlqkmm0jssjifmlnlmo0jsspifnlqknn0juumidolnjtu0juuujgmlmlut0keeipoimtmhh0kggqnpkktljj0kggtmnjlulji0khghmskltmkk0khgvnplkslkk1khhhmskltljj0kigrmpkktmkk0kiigmokltljj0kijgkskkuljj0kisfokkmlmkp0klkglvkktlkk0kllelulkskkk0klmnlwkltlkk0kmlvmsllslkk0knlsmwklslkk0knrxtqqsqlkl0kootqtopplmm0kopkqrlqpmlm0kpqeoopqnlmn0krqkkjmlqmmm0ksspieommlpp0ktwqiexmlmvx0kuste6rvqlso0kuuvgauvmlut0kuvhieqmlmvv0lf' +
'fyookkslkk0lfghnxllrmkk0lfrjrmimqmil0lhgxlukktmkk0lhjplqlltlkk0lkjyoullrmkk0lkkvkmkktmkk0lkmumomlrmll0lljiopkkrmkk0llljnwklrmkk0lllvmtlksmlk0lmljkukksmkk0lmllmtllqnll0lnmenpllqmll0lnmxlmllsmll0lnntlplksmkk0loovkskksmkk0lqplkllltlkk0lrqvjeonnmoo0lrrejgomlnop0lssqkhpllmpq0lstjplqrplln0ltsve8twonto0luukhcrommuv0luumgcvylnvs0luvogauvmmut0lvvfuqtulmvv0lvvtgbvwlmvt0mffqopkltmjj0mggypxklrojj0mhpqvvqtqmjl0mjhmoskksnkk0mjixnqkltmjj0mjklnvlksmkk0mkkunpllqnll1mlmqmplkrnkl0mmmeonllrnkk0moornxllqnll0mopnsqqrnmmn0mpojlhmlqnmm0mpokljmlonnn0mposmlmlommn0mppiwtktoolm0mppmmlllqnll0mqpilllkrnll0mrrmpqopnnmn0mrrrjgnnnmoo0mttelporlnpo0muwukhzyknwy0neepswjlrpii0nffiqpkkrokk0nfforsjmsoii0nffqrrjksojj0nfgkpwllrnkk0nhhxpvlkqnkl0nlnvxujtpnlm0nlqfwurtpokm0nooxollkqnll0nrqvokllpnll0nrsfpnpqkonp0nrtvrrsojnpq0nssomiplkopq0nstgonprknno0ntsjlipmknqq0nttfpooqommm0nutkfauxnpuo0nuwsjgyyknwx0nvvhiexxknwu0nvwroknlkowy0nvxrmjAzkowA0nwvrpkmkknwu1offksnkkrokk0ogfgqrilsnii0ogfkrskkqokk0ohhuqokkrokk0oihhoqkkrokk0oipsrnlkkplo0ojinrwklqokk0okhxrtlkppll0olklqxlkppkk0omlnnxllppll0onqsvvprookm0oppkuwkrooll0oqpuomkkrnkk0oqqqmlllqoll0orsytsprlpmn0ossulknmnonn0osttssrrjonp0ouugrnkmjowu0ouuwhcwxlovs0ovuhicvxlovs0owxgkgyykowy0pefrurjlrqii0pffttrklqqjj0pggfswklrqjj0pgghqpkkqpkk0pggisujlrqii0pggsrnklrpjk0pggxqwklrpjk0pgherxklqpjj0pghkptklrpjj0phgotqkkrpjj0pikkrxklqpkk0pkjxppkksokj0pmnxqnllqpkk0pootowmlopmm0pooxpomlopmm0ppowpxllopll0pqqyspnompmm0prqqpmlkqoll0psspomnllqnn0pstysuppnolm0pvwftolmipyy0pvwglgyykpwx0pvxlmiAljqwA0qeeptvinsohh0qfeyuwjlqqjj0qffrvrjmqqih0qggjqmllqpkk1qggjqpkkrpkk0qggkttkkrqjj0qggorskkqpkk0qhittwkkpqkk0qhivuvkkpqkk0qjjfrulkppll0qmmlrxlkpqll0qnoetxlkpqkk0qolgrskkpqkk0qooxqwkkpqkk0qposqqnllrnn0qpptoknllqoo0qqqgqnlkoqll0qrrynlnlmqnn0qsslqnmloolm0qtuhuusuhqpr0qtuktosthpqq0quqxhbvzlqvp1qvvstqlliqyv0qwuijexykqws0qwvjjfyyjqxv0qwwqkgyzjrxw0qwwymiAAiryw1qwwyqkoljqxz1qwxmolBAiryB0rfenuxjlqrji0rfqyvqkllqjn0rghr' +
'svkkqrjj0rhgjtwllpqlk0rhhguwkkprkk0riiwsvlkorll1rkjwsolkorll0rnmusxllnrll0rnnlrqlkprkk0ropnutoplqmn0rpomupmlnrlm0rpqlywsuhrmo0rqpkqolkqplk0rqqtplomkroo0rrqqomnllrnn0rsskpmmllqnn0rstotpqshrpq0rstyokpojrqr0rsumvusshroq0ruslhcwzlrvp0rvvejhzziryw0rwvvkfxzkqwt0rwxiokBziryB0rwxsliAAiryy0rwyjrmCBiryC0rxykolBBiqyB0seerxtjmpsii0sfehvwimqrih0sfevvvklpsjj0sffpwxkkpsjj0sihhvtklprjk0sjjhtwlknsll0snphyxlsmskl0soqpwsnpnrkl0souwuplkisms0sppqrnnllrnn0srrormnlkroo0srtmyxtrgrpr0sssvrmpmisqq1stskqmmknqmm0sttgxxsufsqq0stuguusthrpr0svteicwzlrvp0svvkkgyAjsxt0svvxkgyAjsxt0swuejfyzjrxt0swvltnmliryw0swwtokBBhszx0swxonjAzjqxA0sxwxwrnkhszx0tffuwvjlpsii0tffvxxjlotii0tggivrjlqrjj0tkjhxsllnsll0tkkqvumlmtll1tkkxtwkkprkk0tlnmtxllntkk0tqtoyvrtirmo0tssrsnpmisqq1tsswsopnhtpq1tssxrnonhtpp1tttwqmqnisqr1tttxrnomispq1ttvjspnlhrou0tvtxiexAktwp0tvuplizBityu0twvpnkBBhtzx0twwlmkBBhtzx0twwltonkhtzx0twwonjAAisyz1twxjqlCAisyC0twxvojAAisyB0twyiqmClitzD0txxiqmCChtzA0txxurmDChtzC0txyyqlCmhszC0uggjyxklotjj0uggxxwlkntkk0uhuixtinhsjr0uikywsllntll0ummjvslkoskk0umnhwxlkmull1uqqvtqomhtoo1urqptpmlltmm0urrwuromgupp1ussltqoqhtpo0utupwtrtgspq0utuswussgtpr0uwuylhzAisyt0uwwiplCChtzA0uwygtoElhtzE0uwyproDCguAD0uwywrmuohuAD1uxwqplBCguAy0uxxjqmCCgtAA1uxxoolBBhszA0uxyjtpEDguAD0veegywimouhh0vepvyujmitjo0vhhxxvklotjj0vhhyxwlkmvkl1vhrpyuklgvkp0vjiwwwkkoukk0vjjyxwklnukk0vnvmyuklgtkt0vpopwwlkmull0vrrgtqnmhuoo0vrrmvqomgupp0vssgvromgupp0vstttxpnhtqq1vttfyutueurr0vtuqsnqnhtrr1vxxpqmCCguAB1vxxvroDDguAB0vxyewrokguAD0vxykuqFFguBE0vxyruqFlfuBF0vxyttoEDguAD0vxywupFDguBE0vywusmCDgvBy0vyynvqFEgvBF0vyynyuurfuBF0woltxwkkmwkk1wpnsvrmmlvmm0wpouwtnmiwnn1wqpxwvlklwll0wqumywllexmv0wrqkvxomfvop1wrqkxumkkvmm0wrqrvsnmivno1wrqsvrnmhwno1wrrsvtllmvll0wsrwuvnqjvom0wssevqnmiunn0wttntoqpgwqr1wttpvrpnfwqq1wtvkwsnmfwqw0wutyroqtgvrp0wuuvutrtevrq0wwstlizDivyq1wwswniADiwzq1wwtqmizDiwyq1wwuykgyBjuxq0wwvvnkBChvzu1wxvwnkBChvAu0wxxtsoDDgwBB0wywqyumkfvBz0wyxfwqqmfwBA0wyyfwr' +
'qkfvBF0wyyjwsGFfwCG0wyykwtolfvBE0wyynxtrlewCG0xhhjyxjlnwjj0xoukyxklexlu0xpolywlkkxll0xporyunlixnn1xqqfxsnmgxoo0xqqlxsnlhwno1xqqwxumlkwll0xqqxxwmkjxmm0xrqfwtmmjxmm0xrreyvomexpp0xrriwrnmgxoo0xrrowsonfxpp1xrrwwsnmgxoo1xrrxxtmljwmm0xspmxxoqfxpo0xsrpyxmmhxnn1xssrvronfwpp1xssyxtomexpp1xstmwrpmfwpq1xsttxtolgxno1xttkvrqnfwqq1xttvvqpofxqq1xtueuqqpfwrs1xtulwrqofxqr1xtuxwspnfwrr1xuteqqpslxpm0xuuwxwtuewqs0xuvusoqpgwru1xuwwvprofwty1xwtnokBEhxzq1xxttqkBEhyAq1xxuhnkBEhyAq0xxvhplCDgxAv1xxvqpmCEgwAv0xxvtqlCDgwAv1xxwlqnDDfvBz0xxxurmvshxAB0xxxvupEEeyCA1xxyxvqFEexCF1xyxisoDDfwBz0xyxsrnDDgwBB1xyxsxtplexCA1xyxwsoDEfwBz1xyygwrrmfwCD1xyytxsGEexCG0yqqqxwlkkxll0ysrvxtoneypp1ysswxtnmgyoo1yssxxtpneypq0ystyxtmlfxmr0ystyyuomeyop1ytpgutqtiAqn0ytpovtqtgBro0ytqgsrpskzpm0ytqlyxqteEqo0ytqrutorjAom0ytqtvtrufBrp0ytquwwptgBqn0ytrmvwrufCro0ytryvxptiCpm0ytsnywqtfEqn0yttrxuqsdArp0yttryxqtcCqo0ytuvvrqofyrs1yuqiywrucFro0yutmvwrudyrp0yutuwrqneyrr1yuuyxuttdyts0yxugpkBEhyAq0yxulplCFgyAr0yywjtpFGezCw0yyxmwrGGdzDB0yyyoxsutdADC0yyypwtHFeyDG0yyyryxqldzDI0yyyuyxnkcAEE0yyyvupEEfyCC1yyyxxvqlexCH0';

const REFS: { v: number[]; bo: number }[] = [];
for (let i = 0; i + 13 <= REF.length; i += 13) {
  const v: number[] = [];
  for (let j = 0; j < 12; j++) v.push(AL.indexOf(REF[i + j]));
  REFS.push({ v, bo: REF[i + 12] === '1' ? 1 : 0 });
}
const mean = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length;
const med = (a: number[]) => { const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };

function rawFeats(g: any): any {
  const d: number[] = g.daily_visits, n = d.length;
  const f3 = mean(d.slice(0, 3)), l3 = mean(d.slice(n - 3));
  const f7 = mean(d.slice(0, 7)), l7 = mean(d.slice(n - 7));
  const all = mean(d), last = d[n - 1], mx = Math.max(...d), md = med(d);
  const ld = d.map((v: number) => Math.log(v + 1));
  let sx = 0, sy = 0;
  for (let i = 0; i < n; i++) { sx += i; sy += ld[i]; }
  const xm = sx / n, ym = sy / n;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (i - xm) * (ld[i] - ym); den += (i - xm) * (i - xm); }
  const slope = den ? num / den : 0;
  const favShare = g.visits > 0 ? g.favorites / g.visits : 0;
  const r = Math.exp(Math.max(-0.05, Math.min(0.15, slope)));
  let proj = g.visits, term = l3;
  for (let k = 0; k < 30; k++) { proj += term; term *= r; }
  const g3 = Math.log((l3 + 1) / (f3 + 1));
  return {
    id: g.id, logV: Math.log(g.visits + 1), logD: Math.log(all + 1), logLast: Math.log(last + 1),
    g3, g7: Math.log((l7 + 1) / (f7 + 1)), slope,
    spike: Math.log((mx + 1) / (md + 1)), favShare,
    gap: Math.log(Math.max(1, 100000 - g.visits)) - Math.log(Math.max(1, proj - g.visits)),
  };
}
const UNI = ['p_logLast', 'p_g3', 'p_slope', 'p_favShare', 'p_logD', 'logV', 'g7', 'spike', 'gap', 'logLast', 'g3', 'slope'];
function vote(q: number[], view: number[]): number {
  const ds: [number, number][] = [];
  for (const r of REFS) {
    let d = 0;
    for (const j of view) { const z = q[j] - r.v[j]; d += z * z; }
    ds.push([Math.sqrt(d) / 6, r.bo]);
  }
  ds.sort((a, b) => a[0] - b[0]);
  let vn = 0, vd = 0;
  for (let i = 0; i < Math.min(25, ds.length); i++) { const w = 1 / (ds[i][0] + 0.25); vn += w * ds[i][1]; vd += w; }
  return vd ? vn / vd : 0;
}
const rankNorm = (a: number[]) => {
  const idx = a.map((_, i) => i).sort((x, y) => a[y] - a[x]);
  const out = new Array(a.length);
  idx.forEach((v, rank) => { out[v] = 1 - rank / Math.max(1, a.length - 1); });
  return out;
};
function solve(snap: any): string[] {
  const games: any[] = snap.games;
  const ratios = games.map((g: any) => { const d = g.daily_visits, n = d.length; return mean(d.slice(n - 3)) / (mean(d.slice(0, 3)) + 1e-9); });
  const platMed = med(ratios);
  if (platMed < 0.91) return [];
  const cap = platMed < 1.06 ? 3 : platMed < 1.3 ? 6 : 10;
  const rows = games.filter((g: any) => g.visits < 25000).map(rawFeats);
  if (!rows.length) return [];
  for (const k of ['logLast', 'g3', 'slope', 'favShare', 'logD']) {
    const arr = rows.map((r: any) => r[k]);
    for (const r of rows) { let c = 0; for (const x of arr) if (x < r[k]) c++; r['p_' + k] = c / Math.max(1, arr.length - 1); }
  }
  const Q = rows.map((r: any) => UNI.map((k, j) => Math.max(0, Math.min(48, Math.round(((r[k] - MU[j]) / SD[j]) * 6) + 24))));
  const a = rankNorm(Q.map((q: number[]) => vote(q, BI)));
  const b = rankNorm(Q.map((q: number[]) => vote(q, GI)));
  const s = Q.map((_, i) => 0.5 * a[i] + 0.5 * b[i]);
  const order = rows.map((r: any, i: number) => [s[i], r.id] as [number, string]).sort((x, y) => y[0] - x[0]);
  return order.slice(0, cap).map(([, id]) => id);
}
const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
let files: string[] = [];
try { files = readdirSync(inDir).filter((f: string) => f.endsWith('.in')); } catch { files = []; }
for (const f of files) {
  const snap = JSON.parse(readFileSync(join(inDir, f), 'utf8'));
  const ranked = solve(snap);
  try { mkdirSync(outDir, { recursive: true }); } catch { /* already there */ }
  writeFileSync(join(outDir, f.replace(/\.in$/, '.out')), JSON.stringify({ ranked }));
}
