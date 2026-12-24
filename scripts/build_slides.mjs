import fs from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const runtime = process.env.DARIJA_CODEX_RUNTIME ||
  path.join(process.env.USERPROFILE, ".cache", "codex-runtimes", "codex-primary-runtime", "dependencies");
const skill = process.env.DARIJA_PRESENTATIONS_SKILL || path.join(
  process.env.USERPROFILE, ".codex", "plugins", "cache", "openai-primary-runtime", "presentations",
  "26.1218.11356", "skills", "presentations",
);
const require = createRequire(path.join(runtime, "node", "bundle.cjs"));
process.env.RUNTIME_NODE_MODULES ||= path.join(runtime, "node", "node_modules");
const { FileBlob, Presentation, PresentationFile } = await import(
  pathToFileURL(require.resolve("@oai/artifact-tool")).href
);
const submission = path.join(root, "submission");
const buildRoot = path.join(root, ".venv");
await fs.mkdir(buildRoot, { recursive: true });
const staging = await fs.mkdtemp(path.join(buildRoot, "slides-"));
const evidence = JSON.parse(await fs.readFile(path.join(submission, "results", "slide_evidence.json"), "utf8"));
const environment = JSON.parse(await fs.readFile(path.join(submission, "results", "environment.json"), "utf8"));
const pptx = process.argv.includes("--preview")
  ? path.join(staging, "preview", "preview.pptx")
  : path.join(submission, "Soutenance_Groupe_8.pptx");
await fs.mkdir(path.dirname(pptx), { recursive: true });

const deck = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const ink = "#142D29";
const teal = "#146D5B";
const paper = "#F9F8F3";
const faded = "#4F675E";
const accent = "#B6E0CC";
const font = "Arial";
const line = { style: "solid", fill: "none", width: 0 };
const percent = value => Number(value).toLocaleString("fr-FR", {
  style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1,
});
const decimal = value => Number(value).toLocaleString("fr-FR", {
  minimumFractionDigits: 3, maximumFractionDigits: 3,
});
const count = value => Number(value).toLocaleString("fr-FR");

function box(slide, name, value, left, top, width, height, style = {}) {
  const shape = slide.shapes.add({
    name, geometry: "textbox", position: { left, top, width, height }, fill: "none", line,
  });
  shape.text = value;
  shape.text.style = {
    typeface: font, color: ink, fontSize: "20pt", insets: { left: 0, top: 0, right: 0, bottom: 0 },
    verticalAlignment: "top", autoFit: "none", ...style,
  };
}

function slide(title, notes, subtitle = "") {
  const page = deck.slides.add();
  page.background.fill = paper;
  box(page, "Title", title, 74, 61, 1135, 61, { fontSize: "34pt", bold: true });
  if (subtitle) box(page, "Subtitle", subtitle, 74, 134, 1124, 65, { fontSize: "18pt", color: faded });
  page.speakerNotes.text = notes;
  return page;
}

function feature(page, title, description, x, y, width = 490) {
  box(page, "Panel heading", title, x, y, width, 44, { bold: true, fontSize: "21pt", color: teal });
  box(page, "Description", description, x, y + 55, width, 90, { fontSize: "19pt" });
}

async function picture(slide, filename, alt, position) {
  const bytes = await fs.readFile(path.join(submission, "figures", filename));
  slide.images.add({
    blob: bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength),
    contentType: "image/png", alt, fit: "contain", position,
  });
}

const cover = deck.slides.add();
cover.background.fill = ink;
box(cover, "Institution", "FST MARRAKECH   /   IRSI 3", 74, 72, 1100, 40, {
  fontSize: "15pt", bold: true, color: accent,
});
box(cover, "Title", "Darija Sentiment\nIntelligence", 72, 200, 1122, 187, {
  fontSize: "60pt", bold: true, color: paper,
});
box(cover, "Subtitle", "Analyse des opinions et de l’e-réputation", 75, 402, 1050, 65, {
  fontSize: "25pt", color: accent,
});
box(cover, "Authors", "MODNIBI MOUAD et MOHAMED ELKHANFAF\nGroupe 8  ·  NLP & Web Analytics  ·  2026–2027",
  75, 555, 1130, 74, { fontSize: "18pt", color: paper });
cover.speakerNotes.text = "Présenter la problématique du groupe et annoncer le cas fictif de livraison.";

const corpus = slide(
  "Deux corpus couvrent les deux alphabets",
  "Sources : https://github.com/LeMGarouani/MAC ; https://github.com/MouadJb/MYC. "
  + "Les 4 étiquettes sont positives, négatives, neutres et mitigées. Les avis de test sont séparés avant vectorisation.",
  `${count(evidence.study.train + evidence.study.validation + evidence.study.test)} avis après nettoyage et déduplication`,
);
feature(corpus, "MAC dialectal", "Tweets en darija avec quatre classes de sentiment.", 75, 235);
feature(corpus, "MYC", "Commentaires YouTube positifs et négatifs, avec des exemples en Arabizi.", 660, 235);
feature(corpus, "Normalisation", "Variantes arabes, diacritiques, allongements, mots vides et préservation des négations.", 75, 450);
feature(corpus, "Validation indépendante", "Séparation entraînement, validation et test. Comparaison BoW, TF-IDF et Word2Vec.", 660, 450);

const classical = slide(
  "Le F1 macro tient compte des classes rares",
  "Sources : experiment.json, model_comparison.csv et confusion_matrices.json. Le choix est fait sur la validation. "
  + "Discuter aussi le nombre d’avis mitigés réellement reconnus.",
  `${evidence.study.selected} sur ${count(evidence.study.test)} avis de test`,
);
box(classical, "Accuracy", percent(evidence.selected.accuracy), 75, 233, 410, 80, {
  fontSize: "52pt", bold: true, color: teal,
});
box(classical, "Accuracy description", `Exactitude · sans emoji ${percent(evidence.study.without_emoji.accuracy)}`, 78, 315, 455, 48, { fontSize: "18pt" });
box(classical, "F1 macro", decimal(evidence.selected.f1_macro), 75, 397, 410, 82, {
  fontSize: "52pt", bold: true, color: teal,
});
box(classical, "F1 description", `F1 macro. ${evidence.mixed_correct}/${evidence.mixed_total} avis mitigés reconnus.`,
  78, 479, 490, 85, { fontSize: "19pt" });
await picture(classical, "selected_confusion_matrix.png", "Matrice de confusion du modèle retenu",
  { left: 545, top: 180, width: 650, height: 482 });

const themes = slide(
  "K-means et CAH pour explorer les thèmes",
  "Sources : cluster_comparison.csv, cluster_terms.csv et theme_clusters.png. "
  + "La silhouette évalue les vecteurs réduits, tandis que le graphique montre deux composantes.",
  `Silhouette à k = ${evidence.clusters[0].k}   K-means ${decimal(evidence.clusters[0].silhouette)}   CAH ${decimal(evidence.clusters[1].silhouette)}`,
);
await picture(themes, "theme_clusters.png", "Projections des groupes K-means et Ward",
  { left: 75, top: 207, width: 1130, height: 410 });
box(themes, "Interpretation", "Les mots représentatifs permettent d’examiner les thèmes associés aux avis.",
  85, 634, 1120, 42, { fontSize: "17pt", color: faded });

const llm = slide(
  "Le rapport d’opinion cite les avis soumis",
  "Source : agent_summary.csv et journal des scénarios. Documentation Ollama : "
  + "https://docs.ollama.com/capabilities/tool-calling. La réussite mesure le contrat automatique. "
  + "La fidélité sémantique des reformulations requiert une lecture.",
  `${environment.ollama_model} sur Ollama et deux outils de projet`,
);
feature(llm, "Sentiments", "Le classifieur attribue un label et une référence à chaque avis.", 75, 225);
feature(llm, "Thèmes", "Le second outil regroupe les commentaires et retourne ses mots représentatifs.", 658, 225);
const agent = evidence.agents.find(row => row.mode === "agent");
const baseline = evidence.agents.find(row => row.mode === "no_agent");
feature(llm, "Scénarios fictifs", `Réussite structurelle sur 10 cas par mode. Agent ${percent(agent.task_success)}. Réponse directe ${percent(baseline.task_success)}.`,
  75, 445);
feature(llm, "Assistant", "La recherche dans le lot récupère les commentaires pertinents et affiche leurs références.", 658, 445);
box(llm, "Label accuracy", `Étiquettes correctes sur les avis fictifs. Agent ${percent(agent.label_accuracy)}. Réponse directe ${percent(baseline.label_accuracy)}.`,
  75, 631, 1115, 45, { fontSize: "17pt", color: faded });

const evaluation = slide(
  "Les variantes LLM partagent le même test",
  "Source : llm_model_comparison.csv. Le petit sous-échantillon est destiné à comparer les réglages. "
  + "Expliquer le seuil prédéfini de 0,62 et sa dépendance aux scores du classifieur.",
  `F1 macro sur ${evidence.llm[0].n} avis de test échantillonnés par alphabet et sentiment`,
);
const displayRows = [
  evidence.llm.find(row => row.method === "Classical"),
  evidence.llm.find(row => row.method === "LLM only" && row.prompt_variant === "definitions" && row.temperature === "0.1"),
  evidence.llm.find(row => row.method === "Hybrid"),
];
for (const [index, row] of displayRows.entries()) {
  const x = 75 + index * 388;
  box(evaluation, "Panel heading", ["Classique", "LLM seul", "Hybride"][index], x, 246, 350, 55, {
    fontSize: "23pt", bold: true,
  });
  box(evaluation, "Macro F1", decimal(row.f1_macro), x, 328, 350, 105, {
    fontSize: "56pt", bold: true, color: teal,
  });
  box(evaluation, "Protocol description", [
    "Modèle sélectionné sur validation", "Définitions des classes, température 0,1",
    "LLM utilisé lorsque le score du modèle classique est faible",
  ][index], x, 475, 345, 100, { fontSize: "18pt", color: faded });
}

const analytics = slide(
  "Le tableau de bord suit les corrections",
  "Source : dashboard_demo.json. Les chiffres montrent un parcours local avec avis fictifs. "
  + "Lancer la démonstration, ouvrir un rapport, enregistrer une correction et montrer les événements.",
  "Mesures issues de la démonstration locale",
);
const demoValues = [
  [count(evidence.dashboard.batches), "Lots analysés"],
  [count(evidence.dashboard.predictions), "Avis soumis"],
  [percent(evidence.dashboard.correction_rate), "Taux de correction"],
  [evidence.dashboard.ratings ? Number(evidence.dashboard.average_rating).toLocaleString("fr-FR", {
    minimumFractionDigits: 1, maximumFractionDigits: 1,
  }) : "—", "Note moyenne", "Note moyenne sur 5"],
];
for (const [index, [value, label, description = label]] of demoValues.entries()) {
  const x = 75 + index * 290;
  box(analytics, label, value, x, 240, 260, 90, { fontSize: "50pt", bold: true, color: teal });
  box(analytics, "Metric description", description, x, 345, 260, 52, { fontSize: "21pt" });
}
feature(analytics, "Parcours de démonstration", "Analyser le lot, consulter le rapport, corriger un avis, vérifier les événements.",
  75, 480, 620);

const close = slide(
  "Limites et perspectives",
  "Conclure sur les limites réellement observées. La sélection et la synthèse des 20 articles sont à compléter "
  + "par le groupe avant le dépôt final.",
);
feature(close, "Classes et alphabets", "Les avis mitigés sont rares et MYC fournit deux classes. Comparer les scores par source.", 75, 199);
feature(close, "Qualité des rapports", "Vérifier les paraphrases avec des locuteurs de darija sur des avis anonymisés.", 658, 199);
feature(close, "Prochaine évaluation", "Mesurer le transfert vers de vrais avis sur des produits et des services.", 75, 451);
feature(close, "État de l’art", "Relier les résultats aux études retenues après lecture et vérification des revues.", 658, 451);

const candidate = path.join(staging, "candidate.pptx");
await (await PresentationFile.exportPptx(deck)).save(candidate);
const { finalizePresentation } = await import(pathToFileURL(
  path.join(skill, "container_tools", "artifact_tool_utils.mjs")
).href);
await finalizePresentation({
  workspaceDir: root, candidatePath: candidate, finalPath: pptx,
  pythonExecutable: path.join(runtime, "python", "python.exe"),
  integrityValidatorPath: path.join(skill, "container_tools", "inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skill, "container_tools", "inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "12192000,6858000"],
  explicitTotalSlideCount: 8, fontPolicy: { basis: "design", families: [font] },
  verifyArtifactToolImport: true, receiptPath: path.join(staging, "validation.json"),
});
const finalDeck = await PresentationFile.importPptx(await FileBlob.load(pptx));
for (const [index, page] of finalDeck.slides.items.entries()) {
  const png = await finalDeck.export({ slide: page, format: "png", scale: 1 });
  await fs.writeFile(path.join(staging, `slide-${index + 1}.png`), new Uint8Array(await png.arrayBuffer()));
}
console.log(pptx);
