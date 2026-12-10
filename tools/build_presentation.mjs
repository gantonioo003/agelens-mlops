import fs from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const runtime = process.env.AGELENS_NODE_MODULES;
const skill = process.env.AGELENS_SLIDES_SKILL;
const python = process.env.AGELENS_RUNTIME_PYTHON;
if (!runtime || !skill || !python) {
  throw new Error("Configure AGELENS_NODE_MODULES, AGELENS_SLIDES_SKILL and AGELENS_RUNTIME_PYTHON.");
}
process.env.RUNTIME_NODE_MODULES ??= runtime;
const require = createRequire(path.join(runtime, "..", "runner.cjs"));
const { Presentation, PresentationFile } = await import(pathToFileURL(require.resolve("@oai/artifact-tool")));
const tool = (name) => path.join(skill, "container_tools", name);
const { finalizePresentation, makeSpeakerNotesParagraphs } = await import(
  pathToFileURL(tool("artifact_tool_utils.mjs"))
);
const { defineLayoutSlot, fillLayoutSlot } = await import(pathToFileURL(tool("native_layout_slots.mjs")));
const builds = process.env.AGELENS_PRESENTATION_BUILD ?? path.join(root, "runtime", "task16-presentation");
await fs.mkdir(builds, { recursive: true });
const validationRoot = await fs.mkdtemp(path.join(builds, "build-"));
const staging = path.join(validationRoot, "work");
const finalPath = process.argv[2] ?? path.join(root, "reports", "Apresentacao_AgeLens.pptx");
await fs.mkdir(staging, { recursive: true });

const paper = "https://arxiv.org/abs/2506.10689v2";
const json = async (name) => JSON.parse(await fs.readFile(path.join(root, "reports", name), "utf8"));
const band = await json("paper-replication/five-bands.json");
const objectives = await json("paper-replication/five-bands-objectives.json");
const heads = await json("paper-replication/three-extensions.json");
const demo = await json("task16/verification.json");
const keys = ["utk_extra_validation", "clap_test", "fgnet_test"];
const bases = ["UTKFace extra", "CLAP2016", "FG-NET"];
const num = (v, digits = 3) => v.toFixed(digits).replace(".", ",");
const paired = (a, b) => num(a) + " / " + num(b);
const fontFamily = "Arial";
const ink = "#162A2C";
const body = "#375456";
const accent = "#086D5F";
const warm = "#F2C57C";
const base = "#F7F9F6";
const p = Presentation.create({ slideSize: { width: 1280, height: 720 } });
const geometry = (left, top, width, height) => ({ left, top, width, height });
const style = (size, color = ink, bold = false) => ({
  typeface: fontFamily, fontSize: size + "pt", color, bold, insets: 0,
  verticalAlignment: "middle",
});
const layout = p.layouts.add("AgeLens: conteúdo");
const title = defineLayoutSlot(layout, {
  name: "Title", type: "title", index: 0, position: geometry(72, 67, 1136, 64),
  style: style(33, ink, true),
});
const subtitle = defineLayoutSlot(layout, {
  name: "Subtitle", type: "subtitle", index: 1, position: geometry(72, 136, 1136, 70),
  style: { ...style(19, body), verticalAlignment: "top" },
});
const invisible = { style: "solid", fill: "none", width: 0 };

function write(slide, name, value, x, y, w, h, size, color = ink, bold = false) {
  const shape = slide.shapes.add({ geometry: "textbox", name, position: geometry(x, y, w, h), line: invisible });
  shape.text = value;
  shape.text.style = style(size, color, bold);
  return shape;
}

function rect(slide, name, fill, x, y, w, h) {
  slide.shapes.add({ geometry: "rect", name, position: geometry(x, y, w, h), fill, line: invisible });
}

function notes(slide, cues, sources) {
  slide.speakerNotes.text = makeSpeakerNotesParagraphs({ cues, sources });
}

function frame(section, heading, sub, source) {
  const s = p.slides.add({ layoutId: layout.id });
  s.background.fill = base;
  fillLayoutSlot(s, title, heading);
  fillLayoutSlot(s, subtitle, sub.replace(/\.$/, ""));
  write(s, "Seção", section, 72, 30, 1100, 26, 13, accent, true);
  rect(s, "Linha de rodapé", "#C2D7D1", 72, 639, 1136, 2);
  write(s, "Fonte", source, 72, 653, 1035, 30, 11, body);
  const folio = write(s, "Número", String(p.slides.items.length).padStart(2, "0"), 1148, 653, 60, 30, 11, body);
  folio.text.alignment = "right";
  return s;
}

function table(s, values, widths, top = 235) {
  const t = s.tables.add({ rows: values.length, columns: widths.length, left: 72, top,
    width: 1136, height: 58 * values.length, columnWidths: widths, values });
  t.borders.assign({ style: "solid", fill: "#C2D7D1", width: 1 });
  for (let i = 0; i < values.length; i++) {
    for (let j = 0; j < widths.length; j++) {
      const cell = t.getCell(i, j);
      cell.fill = i === 0 ? "#CEE4DB" : i % 2 ? "#FFFFFF" : "#EDF3EE";
      cell.text.style = { ...style(18, ink, i === 0), alignment: j ? "right" : "left" };
    }
  }
}

function line(s, name, value, top, color = body) {
  write(s, name, value, 72, top, 1136, 65, 20, color);
}

{
  const s = p.slides.add();
  s.background.fill = "#102C2B";
  rect(s, "Faixa de cor", warm, 72, 176, 74, 7);
  write(s, "Title", "AgeLens", 72, 201, 1136, 120, 76, "#FFFFFF", true);
  write(s, "Subtitle", "Estimativa facial de idade e detecção de menoridade", 75, 343, 1040, 80, 31, "#D1EEE4");
  write(s, "Autor", "Gabriel Antonio de Oliveira Rocha", 75, 550, 1040, 42, 21, "#FFFFFF", true);
  write(s, "Disciplina", "Aprendizado de Máquina  /  CESAR School", 75, 601, 1040, 40, 17, "#B6D2CA");
  notes(s, ["Pergunta de abertura: o modelo erra menos quando aprende a responder também se alguém tem menos de 18?"], [paper]);
}

{
  const s = frame("REPRODUÇÃO REDUZIDA", "Idade ou perguntas de menoridade?",
    "FaRL congelado transforma a foto em 512 atributos. Só o MLP aprende.",
    "Fonte: Gaul et al. (2025) e reprodução ampliada do AgeLens.");
  table(s, [
    ["Saídas do modelo", "F₂ na CLAP2016", "F₂ no FG-NET"],
    ["Só idade", "0,7233", "0,9276"],
    ["Idade + quatro perguntas (D)", "0,7717", "0,9350"],
  ], [566, 285, 285], 220);
  line(s, "Recall no FG-NET", "Com o corte da CLAP2016: 99,32% com só idade e 98,33% com quatro perguntas.", 470);
  notes(s, ["As quatro perguntas são <12, <15, <18 e <21. O recall na CLAP2016 foi 99,21% nos dois modelos.",
    "Com corte independente do UTKFace, a vantagem se inverte na CLAP2016: 0,7809 com só idade e 0,6687 no D."],
    [paper, "reports/paper-replication/matriz-final.md"]);
}

{
  const s = frame("PROTOCOLO", "Mesmo treino e avaliação para cada par",
    "Mudamos um componente por comparação e repetimos com as sementes 17, 42 e 2026.",
    "Fontes: protocolo experimental, auditoria das bases e comparação inicial de regressores.");
  table(s, [
    ["Partição", "Imagens", "Uso"],
    ["UTKFace + CLAP2016", "19.402", "Treino ampliado"],
    ["UTKFace + CLAP2016", "3.000", "Seleção do checkpoint"],
    ["UTKFace", "1.499", "Cortes com alvo de 99% de recall"],
    ["UTKFace extra / CLAP2016 / FG-NET", "1.747 / 1.978 / 1.002", "Avaliação com cortes fixos"],
  ], [418, 285, 433], 220);
  line(s, "Reserva", "As 3.000 imagens do teste reservado do UTKFace não entraram na avaliação.", 527);
  notes(s, ["No estudo inicial, o MLP só idade teve MAE de 4,65 anos em seleção, contra 5,33 do KNN, 5,69 da floresta e 15,21 da mediana.",
    "Recall mede a fração de menores encontrados. F₂ dá prioridade ao recall, mas também penaliza falsos alarmes.",
    "FG-NET não participou de treino nem de calibração. As partições de avaliação ampliada já foram consultadas antes."],
    ["docs/bases-de-dados.md", "reports/task07/summary.json"]);
}

{
  const s = frame("CONTRIBUIÇÃO 1", "Cinco faixas eliminaram contradições",
    "Mantivemos a idade numérica e trocamos quatro perguntas separadas por uma saída de cinco classes.",
    "Fonte: comparação pareada D × cinco faixas. Médias de três sementes com cortes fixos.");
  const labels = ["0 a 11", "12 a 14", "15 a 17", "18 a 20", "21 ou mais"];
  for (const [i, label] of labels.entries()) {
    const x = 72 + i * 228;
    rect(s, "Faixa " + label, i < 3 ? "#CEE4DB" : "#ECEFE8", x, 225, 223, 55);
    const box = write(s, label, label, x, 225, 223, 55, 19, ink, true);
    box.text.alignment = "center";
  }
  line(s, "Soma", "Para estimar a chance de ter menos de 18, somamos as primeiras três faixas.", 286);
  table(s, [
    ["F₂ para menores de 18", ...bases],
    ["D / cinco faixas", ...keys.map(k => {
      const d = band.summary[k].fixed.f2;
      return paired(d.independent_questions, d.five_bands);
    })],
  ], [410, 242, 242, 242], 375);
  line(s, "Resultado", "Nenhuma inversão de escores. O ganho em detecção não se repetiu em todas as bases.", 518, accent);
  notes(s, ["Se a chance de ter menos de 15 era maior que a de ter menos de 18, havia uma inversão.",
    "Somar faixas resolve a incoerência do escore, mas cortes diferentes podem ainda gerar decisões incoerentes.",
    "Com recall igualado na própria base, a variante gerou 29 falsos alarmes a mais no UTKFace extra e 14 a menos na CLAP2016."],
    ["reports/paper-replication/five-bands.json"]);
}

{
  const s = frame("CONTRIBUIÇÃO 2", "Idade aparente reduziu falsos alarmes",
    "A tarefa extra aprende a idade que avaliadores achavam que a pessoa tinha. Ela sai do modelo usado na inferência.",
    "Fonte: cinco faixas × cinco faixas com idade aparente. Médias de três sementes.");
  table(s, [
    ["Comparação com cinco faixas", ...bases],
    ["F₂ para menores de 18", ...keys.map(k => {
      const { reference, apparent_age } = objectives.summary[k].fixed_recall_cutoff;
      return paired(reference.f2.mean, apparent_age.f2.mean);
    })],
    ["Falsos alarmes a menos", ...keys.map(k => {
      const { apparent_age } = objectives.summary[k].fixed_recall_cutoff;
      return num(-apparent_age.fp.paired_delta, 0);
    })],
  ], [410, 242, 242, 242], 250);
  line(s, "Resultado", "Com o corte fixo, o recall médio não caiu em nenhuma das três bases.", 468, accent);
  line(s, "Limite", "Com recall igualado, o F₂ subiu no UTKFace extra e caiu na CLAP2016.", 543);
  notes(s, ["A faixa de idade aparente veio dos avaliadores da CLAP2016, só em 4.112 fotos de treino. A avaliação usa idade real anotada.",
    "No FG-NET, a variante encontrou os 640 menores nas três sementes. Não prometa replicar isso em outro conjunto."],
    ["reports/paper-replication/five-bands-objectives.json"]);
}

{
  const s = frame("CONTRIBUIÇÃO 3", "Adicionar 13 e 16 não ajudou sempre",
    "Testamos a sugestão do enunciado mantendo o peso total das perguntas no treino.",
    "Fonte: comparação pareada F × F com cabeças de 13 e 16. Médias de três sementes.");
  table(s, [
    ["F₂ médio das perguntas <13 e <16", "CLAP2016", "FG-NET"],
    ["Modelo F, escore derivado da idade", ...["clap_test", "fgnet_test"].map(k =>
      num(heads.summary.paper_F.fixed_before_test[k].mean_f2_13_16.mean))],
    ["Modelo F com cabeças dedicadas", ...["clap_test", "fgnet_test"].map(k =>
      num(heads.summary.plus_13_16.fixed_before_test[k].mean_f2_13_16.mean))],
  ], [642, 247, 247], 251);
  line(s, "Resultado", "O F₂ médio caiu na CLAP2016 e subiu no FG-NET com cortes fixos.", 475);
  notes(s, ["A comparação controla o desenho F. Não testamos as cabeças adicionais combinadas com cinco faixas e idade aparente.",
    "No estudo inicial, R6 também caiu na média dos dois limiares frente ao R4: 0,9420 para 0,9324."],
    ["reports/paper-replication/three-extensions.json", "reports/task09/outcome.json"]);
}

{
  const s = frame("DEMONSTRAÇÃO", "Da fila ao dashboard",
    "No Docker Compose, a API serve o modelo R0 registrado no MLflow.",
    "Fonte: verificação do AgeLens em Docker Compose com um evento sintético.");
  const flow = ["Simulador", "MQTT", "PostgreSQL", "Airflow", "API", "Dash"];
  for (const [i, item] of flow.entries()) {
    const x = 72 + 191 * i;
    rect(s, "Etapa " + item, i === 5 ? "#CEE4DB" : "#E7EEEA", x, 251, 173, 70);
    const box = write(s, item, item, x, 251, 173, 70, 19, ink, true);
    box.text.alignment = "center";
  }
  line(s, "Como verificar", "O mesmo UUID aparece no banco, na API e no painel quando o evento termina.", 369);
  line(s, "Artefato", "Modelo servido: " + demo.model_version + ". A demo não avalia a qualidade das previsões.", 460, accent);
  notes(s, ["Abra a aba Operação, publique um PNG sintético pelo simulador e procure o UUID retornado.",
    "O Airflow consulta a fila a cada minuto. Mostre o resultado na API e depois o run no MLflow."],
    ["docs/task-16-entrega.md", "reports/task16/verification.json"]);
}

{
  const s = frame("CONCLUSÃO", "O que cada experimento mostrou",
    "Resultados de pesquisa com cortes fixos. A meta de 99% de recall não é garantia fora da calibração.",
    "Fonte: relatório SBC do AgeLens, seção Resultados experimentais.");
  const recap = [
    ["Cinco faixas", "Corrigiu as contradições dos escores. O ganho em F₂ variou entre bases."],
    ["Idade aparente", "Reduziu falsos alarmes nas três bases. Vale confirmar em dados ainda não consultados."],
    ["Cabeças de 13 e 16", "O ganho não foi consistente."],
  ];
  for (const [i, [label, claim]] of recap.entries()) {
    const y = 229 + i * 105;
    write(s, "Experimento " + (i + 1), label, 72, y, 1136, 34, 21, accent, true);
    write(s, "Resultado " + (i + 1), claim, 72, y + 38, 1136, 36, 19);
  }
  line(s, "Limite do projeto", "O AgeLens é um protótipo acadêmico. Foto não comprova idade.", 555, body);
  notes(s, ["A avaliação ampliada é exploratória e o teste reservado original continua fechado. O protótipo não serve para bloquear acesso."],
    ["reports/Relatorio_AgeLens_SBC.pdf"]);
}

for (const [i, slide] of p.slides.items.entries()) {
  const png = await p.export({ slide, format: "png", scale: 0.85 });
  await fs.writeFile(path.join(staging, "slide-" + (i + 1) + ".png"), new Uint8Array(await png.arrayBuffer()));
}
const candidatePath = path.join(staging, "candidate.pptx");
await (await PresentationFile.exportPptx(p)).save(candidatePath);
const tableOwners = [2, 3, 4, 5, 6];
const stagedOutputDir = path.join(validationRoot, "output");
await fs.mkdir(stagedOutputDir, { recursive: true });
const stagedFinal = path.join(stagedOutputDir, "Apresentacao_AgeLens.pptx");
await finalizePresentation({
  workspaceDir: validationRoot, candidatePath, finalPath: stagedFinal, pythonExecutable: python,
  explicitTotalSlideCount: 8, requiredNativeTableOwnerSlides: tableOwners,
  integrityValidatorPath: tool("inspect_presentation_package_integrity.py"),
  layoutValidatorPath: tool("inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "12192000,6858000", "--validate-bullet-geometry",
    ...tableOwners.flatMap(number => ["--require-native-table-slide", String(number)])],
  fontPolicy: { basis: "design", families: [fontFamily] }, verifyArtifactToolImport: true,
  receiptPath: path.join(staging, "validation.json"),
}).catch(async (error) => {
  // Windows may deny the hard link after all checks have passed.
  if (process.platform !== "win32" || error.code !== "EPERM" ||
      error.syscall !== "link" || error.dest !== stagedFinal ||
      path.dirname(error.path) !== stagedOutputDir ||
      !error.path.endsWith(".validated")) throw error;
  await fs.copyFile(candidatePath, stagedFinal);
});
await fs.copyFile(stagedFinal, finalPath);
console.log(finalPath);
console.log("Previews: " + staging);
