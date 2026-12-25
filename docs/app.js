"use strict";
/* Inférence du réseau dans le navigateur : les mêmes calculs que nn_normes.py. */

const $ = (id) => document.getElementById(id);
const pct = (v) => v > 0.999 ? "> 99,9 %" : (100 * v).toLocaleString("fr-FR", { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + " %";

// ---------------------------------------------------------------- Réseau

let MODELE = null;   // rempli par demarrer()

/** Z = A W + b pour une seule image. */
function lineaire(A, W, b) {
  const Z = b.slice();
  for (let i = 0; i < A.length; i++) {
    if (A[i] === 0) continue;
    const ligne = W[i];
    for (let j = 0; j < Z.length; j++) Z[j] += A[i] * ligne[j];
  }
  return Z;
}

const relu = (Z) => Z.map((z) => Math.max(0, z));

function softmax(Z) {
  const m = Math.max(...Z);
  const e = Z.map((z) => Math.exp(z - m));
  const somme = e.reduce((s, v) => s + v, 0);
  return e.map((v) => v / somme);
}

/** Renvoie les 10 probabilités et les activations des couches cachées. */
function forward(x) {
  const p = MODELE.params, L = p.length / 2, cachees = [];
  let A = x, Z;
  for (let l = 0; l < L; l++) {
    Z = lineaire(A, p[2 * l], p[2 * l + 1]);
    if (l < L - 1) { A = relu(Z); cachees.push(A); }
  }
  return { probas: softmax(Z), cachees };
}

// ---------------------------------------------------------------- Préparation du dessin

/**
 * Met un dessin au format de MNIST : le chiffre tient dans 20 x 20 pixels,
 * et son centre de masse est au milieu d'une image 28 x 28.
 * encre : intensités dans [0, 1], image carrée de côté n. Renvoie null si vide.
 */
function preparer(encre, n) {
  let x0 = n, y0 = n, x1 = -1, y1 = -1;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    if (encre[y * n + x] > 0.1) {
      x0 = Math.min(x0, x); x1 = Math.max(x1, x);
      y0 = Math.min(y0, y); y1 = Math.max(y1, y);
    }
  }
  if (x1 < 0) return null;

  const w = x1 - x0 + 1, h = y1 - y0 + 1, e = 20 / Math.max(w, h);
  const lw = Math.max(1, Math.round(w * e)), lh = Math.max(1, Math.round(h * e));

  // Réduction : chaque petit pixel est la moyenne de la zone qu'il recouvre
  const petit = new Float64Array(lw * lh);
  let masse = 0, mx = 0, my = 0;
  for (let j = 0; j < lh; j++) for (let i = 0; i < lw; i++) {
    const xa = x0 + Math.floor(i * w / lw), xb = Math.max(xa + 1, x0 + Math.ceil((i + 1) * w / lw));
    const ya = y0 + Math.floor(j * h / lh), yb = Math.max(ya + 1, y0 + Math.ceil((j + 1) * h / lh));
    let s = 0;
    for (let y = ya; y < yb; y++) for (let x = xa; x < xb; x++) s += encre[y * n + x];
    const v = s / ((xb - xa) * (yb - ya));
    petit[j * lw + i] = v;
    masse += v; mx += v * i; my += v * j;
  }

  // Centrage sur le centre de masse, sans sortir de l'image
  const borne = (v, max) => Math.min(Math.max(v, 0), max);
  const dx = borne(Math.round(14 - mx / masse), 28 - lw);
  const dy = borne(Math.round(14 - my / masse), 28 - lh);
  const image = new Array(784).fill(0);
  for (let j = 0; j < lh; j++) for (let i = 0; i < lw; i++) image[(j + dy) * 28 + i + dx] = petit[j * lw + i];
  return image;
}

// ---------------------------------------------------------------- Affichage

/** Dessine des valeurs dans [0, 1] sur un canvas, un pixel par valeur, à l'encre. */
function peindre(canvas, valeurs, colonnes, couleur) {
  const lignes = Math.ceil(valeurs.length / colonnes);
  canvas.width = colonnes; canvas.height = lignes;
  const ctx = canvas.getContext("2d"), img = ctx.createImageData(colonnes, lignes);
  valeurs.forEach((v, i) => img.data.set([...couleur, Math.round(255 * Math.min(1, v))], 4 * i));
  ctx.putImageData(img, 0, 0);
}

const sombre = matchMedia("(prefers-color-scheme: dark)");
const encreCouches = () => (sombre.matches ? [237, 240, 255] : [23, 36, 92]);
const colonnes = (n) => 2 ** Math.ceil(Math.log2(Math.sqrt(n)));

let imageCourante = null;

function afficher(image) {
  imageCourante = image;
  if (!MODELE) return;
  const t = MODELE.tailles, vide = !image;
  const r = vide ? { probas: Array(10).fill(0), cachees: t.slice(1, -1).map((n) => Array(n).fill(0)) } : forward(image);
  const max = Math.max(...r.probas), k = r.probas.indexOf(max);

  $("chiffre").textContent = vide ? "?" : k;
  $("confiance").textContent = vide ? "" : max < 0.6 ? `sans être sûr (${pct(max)})` : `sûr à ${pct(max)}`;
  [...$("barres").children].forEach((el, i) => {
    el.classList.toggle("max", !vide && i === k);
    el.style.setProperty("--v", 100 * r.probas[i] + "%");
    el.lastElementChild.textContent = vide ? "" : pct(r.probas[i]);
  });

  const c = encreCouches();
  peindre($("entree"), image || Array(784).fill(0), 28, c);
  r.cachees.slice(0, 2).forEach((A, i) => {
    const m = Math.max(...A) || 1;
    peindre($("cachee" + (i + 1)), A.map((a) => a / m), colonnes(A.length), c);
  });
}

// ---------------------------------------------------------------- Dessin

const zone = $("dessin"), ctx = zone.getContext("2d", { willReadFrequently: true });
ctx.lineWidth = 22; ctx.lineCap = ctx.lineJoin = "round";
ctx.strokeStyle = ctx.fillStyle = "#17245c";
let dernier = null, enAttente = false;

function position(e) {
  const r = zone.getBoundingClientRect();
  return [(e.clientX - r.left) * zone.width / r.width, (e.clientY - r.top) * zone.height / r.height];
}

function lireDessin() {
  enAttente = false;
  const d = ctx.getImageData(0, 0, zone.width, zone.height).data;
  const encre = new Float64Array(zone.width * zone.height);
  for (let i = 0; i < encre.length; i++) encre[i] = d[4 * i + 3] / 255;   // l'opacité = la quantité d'encre
  afficher(preparer(encre, zone.width));
}

function tracer(e) {
  const p = position(e);
  ctx.beginPath(); ctx.moveTo(...dernier); ctx.lineTo(...p); ctx.stroke();
  dernier = p;
  if (!enAttente) { enAttente = true; requestAnimationFrame(lireDessin); }
}

let exempleAffiche = false;
function effacer() {
  ctx.clearRect(0, 0, zone.width, zone.height);
  exempleAffiche = false;
  $("invite").hidden = false;
  afficher(null);
}

zone.addEventListener("pointerdown", (e) => {
  if (exempleAffiche) effacer();              // un nouveau dessin remplace l'exemple
  zone.setPointerCapture(e.pointerId);
  $("invite").hidden = true;
  dernier = position(e);
  tracer(e);
});
zone.addEventListener("pointermove", (e) => { if (dernier) tracer(e); });
for (const fin of ["pointerup", "pointercancel"]) zone.addEventListener(fin, () => { dernier = null; });
$("effacer").addEventListener("click", effacer);

function montrerExemple(k) {
  effacer();
  const pixels = MODELE.exemples[k].map((v) => v / 255), tampon = document.createElement("canvas");
  peindre(tampon, pixels, 28, [23, 36, 92]);
  ctx.drawImage(tampon, 0, 0, zone.width, zone.height);
  $("invite").hidden = true;
  exempleAffiche = true;
  afficher(pixels);
}

// ---------------------------------------------------------------- Mise en place

$("barres").innerHTML = Array.from({ length: 10 }, (_, k) => `<div class="barre"><span>${k}</span><i></i><span></span></div>`).join("");

// Résultats de : python compare.py normes --couches 128 256
const NORMES = [["Spectrale", 0.9563], ["L∞", 0.9065], ["L3", 0.8925], ["L2", 0.8764], ["L1.5", 0.8373], ["L1", 0.3117]];
$("normes").innerHTML = NORMES.map(([nom, v], i) =>
  `<div class="nligne${i ? "" : " max"}"><span>${nom}</span><i style="--v:${100 * v}%"></i><span>${pct(v)}</span></div>`).join("");

async function lireJson(fichier) {
  const r = await fetch(fichier);
  if (!r.ok) throw new Error(`${fichier} : ${r.status}`);
  return r.json();
}

function presenterModele() {
  const T = MODELE.tailles;
  $("n1").textContent = `${T[1]} neurones`;
  $("n2").textContent = `${T[2]} neurones`;
  $("precision").textContent = (100 * MODELE.precision_test).toLocaleString("fr-FR", { maximumFractionDigits: 2 }) + " %";
  $("nbparams").textContent = T.slice(1).reduce((s, n, l) => s + (T[l] + 1) * n, 0).toLocaleString("fr-FR");
  MODELE.exemples.forEach((ex, k) => {
    const b = document.createElement("button"), c = document.createElement("canvas");
    b.type = "button"; b.setAttribute("aria-label", `Exemple : un ${k}`);
    peindre(c, ex.map((v) => v / 255), 28, [23, 36, 92]);
    b.append(c); b.addEventListener("click", () => montrerExemple(k));
    $("exemples").append(b);
  });
}

async function demarrer() {
  try {
    // modele.json = [W1, b1, W2, b2, ...], écrit par exporter.py
    const [params, infos] = await Promise.all([lireJson("modele.json"), lireJson("infos.json")]);
    const tailles = [params[0].length, ...params.filter((_, i) => i % 2).map((b) => b.length)];
    MODELE = { params, tailles, ...infos };
  } catch (e) {
    console.error(e);
    $("etat").textContent = "Le modèle n'a pas pu être chargé. En local, lancez « python -m http.server » dans ce dossier, puis ouvrez http://localhost:8000.";
    return;
  }
  $("etat").hidden = true;
  presenterModele();
  if ($("invite").hidden) lireDessin();   // un dessin a commencé pendant le chargement
  else montrerExemple(2);
}

sombre.addEventListener("change", () => afficher(imageCourante));
demarrer();
