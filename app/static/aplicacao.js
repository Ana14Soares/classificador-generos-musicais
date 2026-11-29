/* ==========================================================================
   aplicacao.js — lógica de interface do classificador de gêneros musicais
   Trabalho Final de Probabilidade e Estatística — IFCE
   ========================================================================== */

(function () {
  "use strict";

   const { features, info, rotulos, urlImagens } =
    JSON.parse(document.getElementById("config").textContent);

  const $ = (id) => document.getElementById(id);

  const formulario       = $("formulario");
  const btnPrever        = $("btn-prever");
  const btnExemplo       = $("btn-exemplo");
  const btnLimpar        = $("btn-limpar");
  const seletorGenero    = $("seletor-genero");
  const avisoErro        = $("aviso-erro");
  const estadoVazio      = $("estado-vazio");
  const resultadoBloco   = $("resultado-conteudo");
  const blocoComparacao  = $("comparacao");
  const faixaCarregada   = $("faixa-carregada");
  const listaRanking     = $("lista-ranking");

  /** Gênero real (código, ex.: "forro") da faixa carregada; null se digitada. */
  let generoRealAtual = null;

  /* ------------------------------------------------------------ utilidades */

  function formatarDuracao(ms) {
    const total = Math.round(ms / 1000);
    const min = Math.floor(total / 60);
    const seg = total % 60;
    return `≈ ${min}min ${String(seg).padStart(2, "0")}s`;
  }

  /**
   * Formata um percentual evitando "100,00%" ou "0,00%" enganosos: o Naive
   * Bayes produz probabilidades extremas, mas nunca exatamente 1 ou 0.
   */
  function formatarPercentual(p) {
    if (p >= 99.995) return "> 99,99%";
    if (p > 0 && p < 0.005) return "0,00%";
    return `${p.toFixed(2).replace(".", ",")}%`;
  }

  function limitar(valor, min, max) {
    return Math.min(max, Math.max(min, valor));
  }

  function arredondar(valor, passo) {
    const casas = (String(passo).split(".")[1] || "").length;
    return Number(valor.toFixed(casas));
  }

  /** Atualiza o texto "≈ Xmin Ys" abaixo do campo de duração. */
  function atualizarAuxiliarDuracao() {
    const aux = $("auxiliar-duration");
    const campo = $("campo-duration_ms");
    if (aux && campo) aux.textContent = formatarDuracao(Number(campo.value));
  }

  /** Pinta a parte preenchida do trilho do controle deslizante. */
  function pintarTrilho(f) {
    const deslizante = $(`faixa-${f}`);
    if (!deslizante) return;
    const pct = ((deslizante.value - info[f].min) / (info[f].max - info[f].min)) * 100;
    deslizante.style.setProperty("--pct", `${limitar(pct, 0, 100)}%`);
  }

  /** Coloca a ilustração do gênero dentro de um contêiner. */
  function definirArte(conteiner, classe) {
    if (!conteiner) return;
    conteiner.innerHTML = `<img src="${urlImagens}${classe}.png" alt="" aria-hidden="true">`;
  }

  /* ----------------------------------------- sincronização slider <-> input */

  features.forEach((f) => {
    if (f === "explicit") return;

    const deslizante = $(`faixa-${f}`);
    const numero = $(`campo-${f}`);
    if (!deslizante || !numero) return;

    // Rolar a página com o cursor sobre um controle não deve alterar valores.
    const protegerDaRoda = (elemento) => {
      elemento.addEventListener("wheel", () => {
        const anterior = elemento.value;
        if (document.activeElement === elemento) elemento.blur();
        requestAnimationFrame(() => {
          if (elemento.value !== anterior) {
            elemento.value = anterior;
            deslizante.value = anterior;
            numero.value = anterior;
            pintarTrilho(f);
            if (f === "duration_ms") atualizarAuxiliarDuracao();
          }
        });
      }, { passive: true });
    };
    protegerDaRoda(deslizante);
    protegerDaRoda(numero);

    deslizante.addEventListener("input", () => {
      numero.value = deslizante.value;
      numero.classList.remove("invalido");
      pintarTrilho(f);
      if (f === "duration_ms") atualizarAuxiliarDuracao();
    });

    numero.addEventListener("input", () => {
      const bruto = parseFloat(numero.value);
      if (Number.isNaN(bruto)) {
        numero.classList.add("invalido");
        return;
      }
      numero.classList.remove("invalido");
      deslizante.value = limitar(bruto, info[f].min, info[f].max);
      pintarTrilho(f);
      if (f === "duration_ms") atualizarAuxiliarDuracao();
    });

    numero.addEventListener("blur", () => {
      const bruto = parseFloat(numero.value);
      numero.value = Number.isNaN(bruto)
        ? info[f].padrao
        : arredondar(limitar(bruto, info[f].min, info[f].max), info[f].passo);
      numero.classList.remove("invalido");
      deslizante.value = numero.value;
      pintarTrilho(f);
      if (f === "duration_ms") atualizarAuxiliarDuracao();
    });

    pintarTrilho(f);
  });

  // Alternador de conteúdo explícito (caso a variável volte ao modelo)
  const checkExplicito = $("campo-explicit-check");
  if (checkExplicito) {
    checkExplicito.addEventListener("change", () => {
      $("campo-explicit").value = checkExplicito.checked ? "1" : "0";
      $("texto-explicit").textContent = checkExplicito.checked ? "Sim" : "Não";
    });
  }

  atualizarAuxiliarDuracao();

  /* ------------------------------------------------- preenchimento do form */

  function definirValores(valores) {
    features.forEach((f) => {
      if (!(f in valores)) return;
      const valor = Number(valores[f]);

      if (f === "explicit") {
        const ligado = valor >= 0.5;
        $("campo-explicit").value = ligado ? "1" : "0";
        $("campo-explicit-check").checked = ligado;
        $("texto-explicit").textContent = ligado ? "Sim" : "Não";
        return;
      }

      const ajustado = arredondar(limitar(valor, info[f].min, info[f].max), info[f].passo);
      $(`campo-${f}`).value = ajustado;
      $(`faixa-${f}`).value = ajustado;
      $(`campo-${f}`).classList.remove("invalido");
      pintarTrilho(f);
    });
    atualizarAuxiliarDuracao();
  }

  /** Volta o ranking para a ordem original, sem probabilidades. */
  function limparRanking() {
    const itens = Array.from(listaRanking.children)
      .sort((a, b) => Number(a.dataset.ordem || 0) - Number(b.dataset.ordem || 0));
    itens.forEach((li, i) => {
      li.classList.remove("destaque");
      li.querySelector(".indice-num").textContent = String(i + 1).padStart(2, "0");
      li.querySelector(".genero-pct").textContent = "—";
      li.querySelector(".genero-barra").style.width = "0";
      listaRanking.appendChild(li);
    });
    $("ranking-nota").textContent = "Faça uma previsão para ordenar";
  }

  Array.from(listaRanking.children).forEach((li, i) => { li.dataset.ordem = i; });

  function restaurarPadroes() {
    const padroes = {};
    features.forEach((f) => { padroes[f] = info[f].padrao; });
    definirValores(padroes);

    generoRealAtual = null;
    faixaCarregada.classList.add("oculto");
    blocoComparacao.classList.add("oculto");
    avisoErro.classList.add("oculto");
    resultadoBloco.classList.add("oculto");
    estadoVazio.classList.remove("oculto");
    $("resultado").className = "cartao-resultado arte-jazz";
    limparRanking();
  }

  btnLimpar.addEventListener("click", restaurarPadroes);

  /* --------------------------------------------- carregar faixa de exemplo */

  btnExemplo.addEventListener("click", async () => {
    const genero = seletorGenero.value;
    const url = genero ? `/exemplo?genero=${encodeURIComponent(genero)}` : "/exemplo";

    btnExemplo.disabled = true;
    try {
      const resposta = await fetch(url);
      const dados = await resposta.json();
      if (!dados.ok) throw new Error(dados.erro || "Não foi possível carregar o exemplo.");

      definirValores(dados.valores);
      generoRealAtual = dados.genero_real;

      $("faixa-nome").textContent = dados.nome;
      $("faixa-artista").textContent = dados.artista;
      $("faixa-genero").textContent = dados.rotulo_real;
      $("faixa-capa").className = `faixa-capa arte-${dados.genero_real}`;
      definirArte($("faixa-capa"), dados.genero_real);
      faixaCarregada.classList.remove("oculto");
      avisoErro.classList.add("oculto");
    } catch (erro) {
      mostrarErro(erro.message);
    } finally {
      btnExemplo.disabled = false;
    }
  });

  /* -------------------------------------------------------------- previsão */

  function mostrarErro(mensagem) {
    avisoErro.textContent = mensagem;
    avisoErro.classList.remove("oculto");
  }

  function definirCarregando(ativo) {
    btnPrever.disabled = ativo;
    btnPrever.querySelector(".btn-texto-conteudo").textContent =
      ativo ? "Calculando…" : "Prever gênero";
    btnPrever.querySelector(".carregando").classList.toggle("oculto", !ativo);
    btnPrever.querySelector(".icone").classList.toggle("oculto", ativo);
  }

  function renderizarRanking(ranking) {
    ranking.forEach((item, indice) => {
      const li = listaRanking.querySelector(`[data-classe="${item.classe}"]`);
      if (!li) return;
      li.classList.toggle("destaque", indice === 0);
      li.querySelector(".indice-num").textContent = String(indice + 1).padStart(2, "0");
      li.querySelector(".genero-pct").textContent = formatarPercentual(item.percentual);
      const barra = li.querySelector(".genero-barra");
      barra.style.width = "0";
      listaRanking.appendChild(li); // reordena: maior probabilidade primeiro
      requestAnimationFrame(() => { barra.style.width = `${item.percentual}%`; });
    });
    $("ranking-nota").textContent = "Da maior para a menor probabilidade";
  }

  function renderizarResultado(dados) {
    estadoVazio.classList.add("oculto");
    resultadoBloco.classList.remove("oculto");

    $("resultado-genero").textContent = dados.rotulo;
    $("resultado-genero").classList.toggle("nome-longo", dados.rotulo.length > 10);
    definirArte($("resultado-arte"), dados.classe);
    $("resultado").className = `cartao-resultado arte-${dados.classe}`;
    $("resultado-confianca").textContent = formatarPercentual(dados.confianca);
    $("texto-confianca").textContent = dados.texto_confianca;

    const barra = $("medidor-barra");
    barra.style.width = "0";
    requestAnimationFrame(() => { barra.style.width = `${dados.confianca}%`; });

    // Comparação com o gênero real, quando a faixa veio da base.
    if (generoRealAtual) {
      const acertou = generoRealAtual === dados.classe;
      const nomeReal = rotulos[generoRealAtual] || generoRealAtual;
      blocoComparacao.className = "comparacao " + (acertou ? "acerto" : "erro");
      $("comparacao-icone").setAttribute("d", acertou ? "M5 12l5 5L20 7" : "M6 6l12 12M18 6L6 18");
      $("comparacao-titulo").textContent = acertou ? "Deu match!" : "Não foi dessa vez";
      $("comparacao-texto").textContent = acertou
        ? `O modelo acertou: a faixa realmente é ${nomeReal}.`
        : `O gênero real desta faixa é ${nomeReal}.`;
      blocoComparacao.classList.remove("oculto");
    } else {
      blocoComparacao.classList.add("oculto");
    }

    renderizarRanking(dados.ranking);
  }

  formulario.addEventListener("submit", async (evento) => {
    evento.preventDefault();
    avisoErro.classList.add("oculto");

    const payload = {};
    let invalido = null;

    for (const f of features) {
      const campo = $(`campo-${f}`);
      const valor = parseFloat(campo.value);
      if (Number.isNaN(valor)) {
        campo.classList.add("invalido");
        invalido = invalido || `Informe um valor numérico para "${info[f].rotulo}".`;
        continue;
      }
      payload[f] = valor;
    }

    if (invalido) {
      mostrarErro(invalido);
      return;
    }

    definirCarregando(true);
    try {
      const resposta = await fetch("/prever", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const dados = await resposta.json();

      if (!dados.ok) {
        mostrarErro(dados.erro || "Não foi possível realizar a previsão.");
        return;
      }
      renderizarResultado(dados);
    } catch (erro) {
      mostrarErro("Falha de comunicação com o servidor. Verifique se a aplicação está em execução.");
    } finally {
      definirCarregando(false);
    }
  });

  // Alterar manualmente qualquer campo invalida a comparação com o gênero real.
  formulario.addEventListener("input", (evento) => {
    if (evento.target.matches(".numero, .deslizante, .alternador-check")) {
      if (generoRealAtual !== null) {
        generoRealAtual = null;
        faixaCarregada.classList.add("oculto");
        blocoComparacao.classList.add("oculto");
      }
    }
  });
})();