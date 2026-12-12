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
const deployment = JSON.parse(await fs.readFile(path.join(root, "configs/deployment-combined.json"), "utf8"));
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
    "Corte da validação da própria base; teste separado. Médias de 17, 42 e 2026.");
  table(s, [
    ["Modelo · F₂ / recall", "UTKFace extra", "CLAP2016"],
    ["Só idade", "0,7367 / 99,59%", "0,7260 / 99,12%"],
    ["Idade + quatro perguntas", "0,7411 / 99,70%", "0,7511 / 99,30%"],
    ["Três contribuições juntas", "0,7669 / 99,70%", "0,7856 / 98,86%"],
  ], [506,315,315], 222);
  line(s, "Recall no UTK", "Com o corte próprio, D e o combinado encontraram 327 dos 328 menores em cada semente.", 487);
  notes(s, ["D superou só idade em duas sementes no UTKFace e em três na CLAP. Com o corte UTK na CLAP, só idade ganha em F₂: 0,7809 contra 0,6687."], [paper, "reports/paper-replication/combined-cutoffs.json"]);
}

{
  const s = frame("PROTOCOLO", "Mesmo treino e avaliação para cada par",
    "Mudamos um componente por comparação e repetimos com as sementes 17, 42 e 2026.",
    "Fontes: protocolo experimental, auditoria das bases e comparação inicial de regressores.");
  table(s, [
    ["Partição", "Imagens", "Uso"],
    ["UTKFace + CLAP2016", "19.402", "Treino ampliado"],
    ["UTKFace + CLAP2016", "3.000", "Seleção do checkpoint"],
    ["UTK calibração / CLAP validação", "1.499 / 1.500", "Cortes para recall ≥99%"],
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
    "Fonte: comparação pareada D × cinco faixas. Cortes UTK; sementes 17, 42 e 2026.");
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
    "Fonte: controle comum D, cortes UTK; sementes 17, 42 e 2026. Sem faixas.");
  table(s, [
    ["F₂ para menores de 18", ...bases],
    ["Controle D", "0,7411", "0,6687", "0,9239"],
    ["D + aparente", "0,7515", "0,6883", "0,9247"],
  ], [410, 242, 242, 242], 250);
  line(s, "Resultado", "Na CLAP2016: cerca de 85 falsos alarmes a menos; recall de 100% para 99,82%.", 490);
  notes(s, ["Aparente é supervisão extra só no treino. A dupla com faixas é outro experimento."], ["reports/paper-replication/common-control.json"]);
}

{
  const s = frame("CONTRIBUIÇÃO 3", "Adicionar 13 e 16 não ajudou sempre",
    "Testamos a sugestão do enunciado mantendo o peso total das perguntas no treino.",
    "Fonte: D × D com 13 e 16. Corte UTK; F₂ médio dos dois limites e três sementes.");
  table(s, [
    ["F₂ médio <13 e <16", ...bases],
    ["D, usa idade estimada", "0,905", "0,854", "0,913"],
    ["D + perguntas 13/16", "0,882", "0,802", "0,928"],
  ], [410, 242, 242, 242], 250);
  line(s, "Resultado", "A melhora nos dois limites ocorreu apenas no FG-NET.", 490);
  notes(s, ["Não confundir estas métricas com F₂ abaixo de 18."], ["reports/paper-replication/common-control.json"]);
}

{
  const s = frame("DEMONSTRAÇÃO", "Da fila ao dashboard",
    "Modelo combinado, semente " + deployment.seed + ": a escolha do corte não muda os pesos.",
    "Fontes: configuração de implantação e roteiro de demonstração do AgeLens.");
  const flow = ["Envio da foto", "MQTT", "PostgreSQL", "Airflow", "API", "Dash"];
  for (const [i, item] of flow.entries()) {
    const x = 72 + 191 * i;
    rect(s, "Etapa " + item, i === 5 ? "#CEE4DB" : "#E7EEEA", x, 251, 173, 70);
    const box = write(s, item, item, x, 251, 173, 70, 19, ink, true);
    box.text.alignment = "center";
  }
  line(s, "Como verificar", "O mesmo UUID aparece no banco, na API e no painel quando o evento termina.", 369);
  line(s, "Artefato", "head.pt vem no repositório para pesquisa não comercial. O FaRL é obtido separadamente.", 460, accent);
  notes(s, ["Em Operação, envie um PNG sintético, escolha o corte próprio UTKFace ou o médio UTKFace + CLAP e clique em Analisar.",
    "No evento concluído, abra Ver detalhes. A idade de referência é opcional e não entra no modelo. Versão: " + deployment.version + "."],
    ["docs/task-16-entrega.md", "configs/deployment-combined.json"]);
}

{
  const s = frame("CONCLUSÃO", "O que cada experimento mostrou",
    "O resultado depende de onde a régua é escolhida e da meta de recall.",
    "Menores de 18, médias das sementes 17, 42 e 2026. FG-NET não entrou na calibração.");
  const recap = [
    ["UTKFace extra: três ideias com corte próprio", "F₂ 0,7669 e recall 99,70%. Com o médio: F₂ 0,8140, mas recall 98,98%."],
    ["CLAP: trocar a origem do corte inverte a ordem", "Quatro perguntas superam só idade com corte próprio, mas perdem com o médio ou com o do UTK."],
    ["FG-NET: corte da validação CLAP", "Só idade: F₂ 0,9283 / recall 99,32%. Quatro perguntas: 0,9345 / 98,80%."],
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
