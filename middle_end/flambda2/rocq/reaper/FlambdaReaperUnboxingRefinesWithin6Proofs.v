(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The proofs of FlambdaReaperUnboxingRefinesWithin6Spec.v. Nothing here
   needs review.

   [rebuilt_closed_graph]: [poisoned_tables F T] is closed on
   [rebuilt_graph], the graph of FlambdaReaperUnboxingRefinesWithin3Proofs
   .v ([poison_graph]) at the facts of [FF] alone, rule by rule as
   [poison_closed] there, with the conditions of [unit_poison_ok] asked of
   the facts of [FF] and those on the constants of
   [rebuilt_constants_ok] ([rebuilt_poison_ok_spec]).
   [rebuilt_graph_renamed]: the facts of [F1] that pass [facts_poison_ok]
   renamed are in [rebuilt_graph]. The rest is as in
   FlambdaReaperUnboxingRefinesWithin3Proofs.v. [within_rebuilt]: each
   fact of [FF] is one of [F], which [unit_poison_ok] covers, or poison,
   whose conditions give those of [rebuilt_poison_ok].

   The plain class: [plain_unit_poison_reads] is
   FlambdaReaperUnboxingRefinesWithin6PoisonProofs.v.
   [plain_analysis_within_rebuilt]: the relation of the two runs of the
   traversal (FlambdaReaperUnboxingRefinesWithin5SimProofs.v) gives a
   renaming of made nodes under which the facts of the first rebuilt unit
   are within the unit's up to poison, with the solution's side of the
   poison ([facts_poison_of_within]); [unit_poison_reads_ok] covers the
   facts of the unit among them ([rebuilt_of_reads]), and [callees_used]
   the aliases on any source, whose callees the renaming leaves as they
   are ([aliases_of_callees]). [dead_read]: the usages of the unused
   block and the constants are computed. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaSemanticsProofs
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesProofs FlambdaReaperLeast
  FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesCallsSimProofs
  FlambdaReaperUnboxingRefinesReachSpec FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesOver2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin6Spec
  FlambdaReaperUnboxingRefinesReach3Proofs
  FlambdaReaperUnboxingRefinesCallsProofs
  FlambdaReaperUnboxingRefinesUnitFlowProofs
  FlambdaReaperUnboxingRefinesWithinProofs
  FlambdaReaperUnboxingRefinesWithin2Proofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperLocalFieldsProofs
  FlambdaReaperCallingConventionsSpec FlambdaReaperCallingConventionsProofs
  FlambdaReaperNeverReturnsSpec
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin5Proofs FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithin6PoisonProofs.
From OxCamlFlambda2 Require Import FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin5SimProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation poison_graph := poison_graph (only parsing).
  Abbreviation P_alias_S := P_alias_S (only parsing).
  Abbreviation P_any_source_S := P_any_source_S (only parsing).
  Abbreviation P_any_source_U := P_any_source_U (only parsing).
  Abbreviation P_has_source_S := P_has_source_S (only parsing).
  Abbreviation P_has_source_U := P_has_source_U (only parsing).
  Abbreviation P_any_source := P_any_source (only parsing).
  Abbreviation poison_constructor_spec :=
    poison_constructor_spec (only parsing).
  Abbreviation poison_argument_spec := poison_argument_spec (only parsing).
  Abbreviation P_any_source_false := P_any_source_false (only parsing).
  Abbreviation P_alias := P_alias (only parsing).
  Abbreviation unused_has_usage := unused_has_usage (only parsing).
  Abbreviation P_has_source := P_has_source (only parsing).
  Abbreviation unused_alias := unused_alias (only parsing).
  Abbreviation unused_any_usage := unused_any_usage (only parsing).
  Abbreviation unused_accessor := unused_accessor (only parsing).
  Abbreviation unused_use := unused_use (only parsing).
  Abbreviation facts_poison_graph := facts_poison_graph (only parsing).
  Abbreviation in_rename2 := in_rename2 (only parsing).
  Abbreviation in_rename3 := in_rename3 (only parsing).
  Abbreviation in_rename_triple := in_rename_triple (only parsing).
  Abbreviation inb_In := inb_In (only parsing).
  Abbreviation flow_reach2_used := flow_reach2_used (only parsing).
  Abbreviation over_reach_used := over_reach_used (only parsing).
  Abbreviation rem_reach_used := rem_reach_used (only parsing).
  Abbreviation not_unused := not_unused (only parsing).
End W3P.
Module W5P.
  Import FlambdaReaperUnboxingRefinesWithin5Proofs.
  Abbreviation no_local_slots := no_local_slots (only parsing).
  Abbreviation auto_dead_call := auto_dead_call (only parsing).
  Abbreviation unused_constants := unused_constants (only parsing).
End W5P.
Module W6PP.
  Import FlambdaReaperUnboxingRefinesWithin6PoisonProofs.
  Abbreviation plain_unit_poison_reads_sim :=
    plain_unit_poison_reads_sim (only parsing).
End W6PP.

(* ======================================================================== *)
(* The unit's tables with poison, at the facts of the first rebuilt unit    *)
(* ======================================================================== *)

Section Rebuilt.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Variable FF : facts.

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation G := (graph_of_facts F).
Local Abbreviation PG := (W3P.poison_graph is_local F T).
Local Abbreviation consts := Node_all_constants.

(* [poison_graph] at the facts of [FF]. *)
Definition rebuilt_graph : graph :=
  {| g_alias := fun a b => In (a, b) (f_alias FF) ∧ g_alias PG a b;
     g_use := fun a b => In (a, b) (f_use FF) ∧ g_use PG a b;
     g_accessor := fun a f b =>
       In (a, f, b) (f_accessor FF) ∧ g_accessor PG a f b;
     g_constructor := fun b f a =>
       In (b, f, a) (f_constructor FF) ∧ g_constructor PG b f a;
     g_argument := fun a i b =>
       In (a, i, b) (f_argument FF) ∧ g_argument PG a i b;
     g_parameter := fun b i a =>
       In (b, i, a) (f_parameter FF) ∧ g_parameter PG b i a;
     g_propagate := fun i t f =>
       In (i, t, f) (f_propagate FF) ∧ g_propagate PG i t f;
     g_alias_if_any_source := fun c t f =>
       In (c, t, f) (f_alias_if_any_source FF)
       ∧ g_alias_if_any_source PG c t f;
     g_any_usage := fun a => In a (f_any_usage FF) ∧ g_any_usage PG a;
     g_any_source := fun a => In a (f_any_source FF) ∧ g_any_source PG a;
     g_any_source_if_used := fun i x =>
       In (i, x) (f_any_source_if_used FF) ∧ g_any_source_if_used PG i x;
     g_zero_alloc_source := fun a =>
       In a (f_zero_alloc_source FF) ∧ g_zero_alloc_source PG a |}.

Hypothesis HS : closed is_local G S.

(* What [rebuilt_poison_ok] says of the facts of [FF]. *)
Hypothesis Haias : ∀ c t f,
  (c, t, f) ∈ f_alias_if_any_source FF -> c ∈ U -> s_alias P t f = true.
Hypothesis Harg_from : ∀ f i b,
  (f, i, b) ∈ f_argument FF -> f ∈ U -> s_has_usage P b = true.
Hypothesis Harg_base : ∀ f i b,
  (f, i, b) ∈ f_argument FF -> b ∈ U -> s_any_usage P f = true.
Hypothesis Hcons : ∀ b relation f,
  (b, relation, f) ∈ f_constructor FF -> f ∈ U -> s_has_source P b = true.
Hypothesis Hacc : ∀ t relation b,
  (t, relation, b) ∈ f_accessor FF -> b ∈ U -> is_local relation = false.
(* And of the constants. *)
Hypothesis Hcu : ∀ a u,
  s_usages S a u = true -> a ∈ U -> s_any_usage S consts = false ->
  s_usages S consts u = true.
Hypothesis Hcc : ∀ b relation,
  (b, relation, consts) ∈ f_constructor FF -> s_any_usage S b = true ->
  is_local relation = false -> s_any_usage S consts = true.
Hypothesis Hca : ∀ i w,
  (consts, i, w) ∈ f_argument FF -> s_any_source P w = true ->
  s_any_usage S consts = true.

Lemma P_alias_S (t f : node) : s_alias S t f = true -> s_alias P t f = true.
Proof. exact (W3P.P_alias_S F T t f). Qed.

Lemma P_any_source_S (n : node) :
  s_any_source S n = true -> s_any_source P n = true.
Proof. exact (W3P.P_any_source_S F T n). Qed.

Lemma P_any_source_U (n : node) : n ∈ U -> s_any_source P n = true.
Proof. exact (W3P.P_any_source_U F T n). Qed.

Lemma P_has_source_S (n : node) :
  s_has_source S n = true -> s_has_source P n = true.
Proof. exact (W3P.P_has_source_S F T n). Qed.

Lemma P_has_source_U (n : node) : n ∈ U -> s_has_source P n = true.
Proof. exact (W3P.P_has_source_U F T n). Qed.

Lemma P_any_usage (n : node) : s_any_usage P n = s_any_usage S n.
Proof. reflexivity. Qed.

Lemma P_has_usage (n : node) : s_has_usage P n = s_has_usage S n.
Proof. reflexivity. Qed.

Lemma P_usages (a b : node) : s_usages P a b = s_usages S a b.
Proof. reflexivity. Qed.

Lemma P_sources (a b : node) : s_sources P a b = s_sources S a b.
Proof. reflexivity. Qed.

Lemma P_reading_field (f : field) (n : node) :
  s_reading_field P f n = s_reading_field S f n.
Proof. reflexivity. Qed.

Lemma P_escaping_field (f : field) (n : node) :
  s_escaping_field P f n = s_escaping_field S f n.
Proof. reflexivity. Qed.

Lemma P_field_used (n : node) (f : field) :
  s_field_used P n f = s_field_used S n f.
Proof. reflexivity. Qed.

(* [poisoned_tables F T] is closed on [rebuilt_graph]: as
   [W3P.poison_closed], the conditions on the nodes with no use asked of
   the facts of [FF] alone. *)
Lemma rebuilt_closed_graph : closed is_local rebuilt_graph P.
Proof.
  split; cbn [rebuilt_graph W3P.poison_graph g_alias g_use g_accessor
              g_constructor g_argument g_parameter g_propagate
              g_alias_if_any_source g_any_usage g_any_source
              g_any_source_if_used g_zero_alloc_source];
    intros;
    rewrite ?P_any_usage, ?P_has_usage, ?P_usages, ?P_sources,
      ?P_reading_field, ?P_escaping_field, ?P_field_used in *;
    repeat match goal with
      | H : In _ (f_alias FF) ∧ _ |- _ => destruct H as [_ H]
      | H : In _ (f_use FF) ∧ _ |- _ => destruct H as [_ H]
      | H : In _ (f_accessor FF) ∧ _ |- _ => destruct H as [Hfac H]
      | H : In _ (f_constructor FF) ∧ _ |- _ => destruct H as [Hfco H]
      | H : In _ (f_argument FF) ∧ _ |- _ => destruct H as [Hfar H]
      | H : In _ (f_parameter FF) ∧ _ |- _ => destruct H as [_ H]
      | H : In _ (f_propagate FF) ∧ _ |- _ => destruct H as [_ H]
      | H : In _ (f_alias_if_any_source FF) ∧ _ |- _ =>
        destruct H as [Hfai H]
      | H : In _ (f_any_usage FF) ∧ _ |- _ => destruct H as [_ H]
      | H : In _ (f_any_source FF) ∧ _ |- _ => destruct H as [_ H]
      | H : In _ (f_any_source_if_used FF) ∧ _ |- _ => destruct H as [_ H]
      | H : In _ (f_zero_alloc_source FF) ∧ _ |- _ => destruct H as [_ H]
      end.
  - (* alias_input *)
    match goal with H : _ ∨ _ |- _ => destruct H as [H | H] end;
      [ apply P_alias_S; exact (alias_input _ _ _ HS _ _ H) | exact H ].
  - (* alias_propagate *)
    match goal with H : _ ∨ _ |- _ => destruct H as [H | H] end;
      [ apply P_alias_S; eapply (alias_propagate _ _ _ HS); eassumption
      | auto ].
  - (* alias_if_any_source *)
    rename H into Has, H0 into H.
    destruct H as [H | H]; [ | exact (H Has) ].
    apply W3P.P_any_source in Has as [Has | Has];
      [ apply P_alias_S; exact (alias_if_any_source _ _ _ HS _ _ _ Has H)
      | exact (Haias _ _ _ Hfai Has) ].
  - (* alias_constructor_usage *)
    rename H into Hc, H0 into Hu, H1 into Ha, H2 into Hac.
    destruct Hc as [Hc | Hc];
      [ apply P_alias_S;
        exact (alias_constructor_usage _ _ _ HS _ _ _ _ _ Hc Hu Ha Hac) | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (-> & _ & Hp & _).
    exact (Hp _ _ Hac (or_introl (conj Hu Ha))).
  - (* alias_local_constructor_usage *)
    rename H into Hl, H0 into Hc, H1 into Hu, H2 into Hac.
    destruct Hc as [Hc | Hc];
      [ apply P_alias_S;
        exact (alias_local_constructor_usage _ _ _ HS _ _ _ _ _ Hl Hc Hu Hac)
      | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (-> & _ & Hp & _).
    exact (Hp _ _ Hac (or_intror (or_introl (conj Hl Hu)))).
  - (* alias_parameter_usage *)
    rename H into Hp, H0 into Hu, H1 into Ha, H2 into Har.
    destruct Har as [Har | Har];
      [ apply P_alias_S;
        exact (alias_parameter_usage _ _ _ HS _ _ _ _ _ Hp Hu Ha Har) | ].
    destruct (W3P.poison_argument_spec _ _ _ _ _ Har) as (-> & _ & _ & Hpar).
    exact (Hpar _ _ Hp (or_introl (conj Hu Ha))).
  - (* alias_accessor_source *)
    rename H into Hac, H0 into Hs, H1 into Ha, H2 into Hc.
    destruct Hc as [Hc | Hc];
      [ apply P_alias_S;
        exact (alias_accessor_source _ _ _ HS _ _ _ _ _ Hac Hs
                 (proj1 (W3P.P_any_source_false _ _ _ Ha)) Hc) | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (-> & _ & Hp & _).
    exact (Hp _ _ Hac (or_intror (or_intror (or_introl (conj Hs Ha))))).
  - (* alias_local_accessor_source *)
    rename H into Hl, H0 into Hac, H1 into Hs, H2 into Hc.
    destruct Hc as [Hc | Hc];
      [ apply P_alias_S;
        exact (alias_local_accessor_source _ _ _ HS _ _ _ _ _ Hl Hac Hs Hc)
      | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (-> & _ & Hp & _).
    exact (Hp _ _ Hac (or_intror (or_intror (or_intror (conj Hl Hs))))).
  - (* alias_escaping_reading *)
    apply P_alias_S. eapply (alias_escaping_reading _ _ _ HS); eassumption.
  - (* alias_argument_source *)
    rename H into Har, H0 into Hs, H1 into Ha, H2 into Hp.
    destruct Har as [Har | Har];
      [ apply P_alias_S;
        exact (alias_argument_source _ _ _ HS _ _ _ _ _ Har Hs
                 (proj1 (W3P.P_any_source_false _ _ _ Ha)) Hp) | ].
    destruct (W3P.poison_argument_spec _ _ _ _ _ Har) as (-> & _ & _ & Hpar).
    exact (Hpar _ _ Hp (or_intror (conj Hs Ha))).
  - (* has_usage_any *)
    eapply (has_usage_any _ _ _ HS); eassumption.
  - (* has_usage_alias *)
    rename H into Hh, H0 into Ha.
    apply W3P.P_alias in Ha as [Ha | [-> Hu]];
      [ exact (has_usage_alias _ _ _ HS _ _ Hh Ha)
      | rewrite (W3P.unused_has_usage _ _ _ Hu) in Hh; discriminate Hh ].
  - (* has_usage_accessor *)
    eapply (has_usage_accessor _ _ _ HS); eassumption.
  - (* has_usage_argument *)
    rename H into Hs, H0 into Har.
    destruct Har as [Har | Har].
    + apply W3P.P_has_source in Hs as [Hs | Hs];
        [ exact (has_usage_argument _ _ _ HS _ _ _ Hs Har)
        | exact (Harg_from _ _ _ Hfar Hs) ].
    + destruct (W3P.poison_argument_spec _ _ _ _ _ Har) as (_ & _ & Hu & _).
      exact Hu.
  - (* has_source_any *)
    rename H into Has.
    apply W3P.P_any_source in Has as [Has | Has];
      [ apply P_has_source_S; exact (has_source_any _ _ _ HS _ Has)
      | apply P_has_source_U; exact Has ].
  - (* has_source_alias *)
    rename H into Hs, H0 into Ha.
    apply W3P.P_alias in Ha as [Ha | [-> Hu]];
      [ | apply P_has_source_U; exact Hu ].
    apply W3P.P_has_source in Hs as [Hs | Hs];
      [ apply P_has_source_S; exact (has_source_alias _ _ _ HS _ _ Hs Ha)
      | apply P_has_source_U; exact (W3P.unused_alias _ _ _ HS _ _ Hs Ha) ].
  - (* has_source_constructor *)
    rename H into Hs, H0 into Hc.
    destruct Hc as [Hc | Hc].
    + apply W3P.P_has_source in Hs as [Hs | Hs];
        [ apply P_has_source_S;
          exact (has_source_constructor _ _ _ HS _ _ _ Hs Hc)
        | exact (Hcons _ _ _ Hfco Hs) ].
    + destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc)
        as (_ & _ & _ & Hh & _).
      exact Hh.
  - (* has_source_function_slot *)
    rename H into Hc, H0 into Hf.
    destruct Hc as [Hc | Hc];
      [ apply P_has_source_S;
        exact (has_source_function_slot _ _ _ HS _ _ _ Hc Hf) | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (_ & (y & Hy) & _).
    apply P_has_source_S. exact (has_source_function_slot _ _ _ HS _ _ _ Hy Hf).
  - (* has_source_parameter *)
    apply P_has_source_S. eapply (has_source_parameter _ _ _ HS); eassumption.
  - (* any_usage_use *)
    rename H into Hh, H0 into Hu.
    destruct Hu as [Hu | [Hu _]];
      [ exact (any_usage_use _ _ _ HS _ _ Hh Hu) | exact (Hu Hh) ].
  - (* any_usage_alias *)
    rename H into Hau, H0 into Ha.
    apply W3P.P_alias in Ha as [Ha | [-> Hu]];
      [ exact (any_usage_alias _ _ _ HS _ _ Hau Ha)
      | rewrite (W3P.unused_any_usage _ _ _ HS _ Hu) in Hau;
        discriminate Hau ].
  - (* any_usage_constructor *)
    rename H into Hau, H0 into Hc, H1 into Hl.
    destruct Hc as [Hc | Hc];
      [ exact (any_usage_constructor _ _ _ HS _ _ _ Hau Hc Hl) | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (-> & _).
    exact (Hcc _ _ Hfco Hau Hl).
  - (* any_usage_argument *)
    rename H into Has, H0 into Har.
    destruct Har as [Har | Har];
      [ | destruct (W3P.poison_argument_spec _ _ _ _ _ Har) as (-> & _);
          exact (Hca _ _ Hfar Has) ].
    apply W3P.P_any_source in Has as [Has | Has];
      [ exact (any_usage_argument _ _ _ HS _ _ _ Has Har)
      | exact (Harg_base _ _ _ Hfar Has) ].
  - (* any_source_input *)
    apply P_any_source_S. eapply (any_source_input _ _ _ HS); eassumption.
  - (* any_source_zero_alloc *)
    apply P_any_source_S. eapply (any_source_zero_alloc _ _ _ HS);
      eassumption.
  - (* any_source_if_used *)
    rename H into Hau, H0 into H.
    destruct H as [H | H];
      [ apply P_any_source_S; exact (any_source_if_used _ _ _ HS _ _ Hau H)
      | exact (H Hau) ].
  - (* any_source_alias *)
    rename H into Ha, H0 into Has.
    apply W3P.P_alias in Ha as [Ha | [-> Hu]];
      [ | apply P_any_source_U; exact Hu ].
    apply W3P.P_any_source in Has as [Has | Has];
      [ apply P_any_source_S; exact (any_source_alias _ _ _ HS _ _ Ha Has)
      | apply P_any_source_U; exact (W3P.unused_alias _ _ _ HS _ _ Has Ha) ].
  - (* any_source_parameter *)
    apply P_any_source_S. eapply (any_source_parameter _ _ _ HS);
      eassumption.
  - (* any_source_accessor *)
    rename H into Has, H0 into Hac, H1 into Hl.
    apply W3P.P_any_source in Has as [Has | Has];
      [ apply P_any_source_S;
        exact (any_source_accessor _ _ _ HS _ _ _ Has Hac Hl)
      | apply P_any_source_U;
        exact (W3P.unused_accessor _ _ _ HS _ _ _ Has Hac) ].
  - (* any_source_use *)
    rename H into Hs, H0 into Hu.
    destruct Hu as [Hu | [_ Hu]]; [ | exact (Hu Hs) ].
    apply W3P.P_has_source in Hs as [Hs | Hs];
      [ apply P_any_source_S; exact (any_source_use _ _ _ HS _ _ Hs Hu)
      | apply P_any_source_U; exact (W3P.unused_use _ _ _ HS _ _ Hs Hu) ].
  - (* any_usage_input *)
    match goal with H : _ ∨ _ |- _ => destruct H as [H | H] end;
      [ exact (any_usage_input _ _ _ HS _ H) | exact H ].
  - (* usages_accessor *)
    eapply (usages_accessor _ _ _ HS); eassumption.
  - (* usages_argument *)
    rename H into Har, H0 into Ha.
    destruct Har as [Har | Har];
      [ exact (usages_argument _ _ _ HS _ _ _ Har Ha) | ].
    destruct (W3P.poison_argument_spec _ _ _ _ _ Har) as (_ & (y & Hy) & _).
    exact (usages_argument _ _ _ HS _ _ _ Hy Ha).
  - (* usages_alias *)
    rename H into Hu, H0 into Ha1, H1 into Ha, H2 into Ha2.
    apply W3P.P_alias in Ha as [Ha | [-> Hn]];
      [ exact (usages_alias _ _ _ HS _ _ _ Hu Ha1 Ha Ha2)
      | exact (Hcu _ _ Hu Hn Ha2) ].
  - (* sources_constructor *)
    rename H into Hc, H0 into Ha.
    apply W3P.P_any_source_false in Ha as [Ha _].
    destruct Hc as [Hc | Hc];
      [ exact (sources_constructor _ _ _ HS _ _ _ Hc Ha) | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (_ & (y & Hy) & _).
    exact (sources_constructor _ _ _ HS _ _ _ Hy Ha).
  - (* sources_parameter *)
    rename H into Hp, H0 into Ha.
    exact (sources_parameter _ _ _ HS _ _ _ Hp
             (proj1 (W3P.P_any_source_false _ _ _ Ha))).
  - (* sources_alias *)
    rename H into Hs, H0 into Ha1, H1 into Ha, H2 into Ha2.
    apply W3P.P_any_source_false in Ha1 as [Ha1 _].
    apply W3P.P_any_source_false in Ha2 as [Ha2 Hn2].
    apply W3P.P_alias in Ha as [Ha | [-> Hu]];
      [ exact (sources_alias _ _ _ HS _ _ _ Hs Ha1 Ha Ha2)
      | contradiction ].
  - (* escaping_field_rule *)
    rename H into Hau, H0 into Hc, H1 into Hl.
    destruct Hc as [Hc | Hc];
      [ exact (escaping_field_rule _ _ _ HS _ _ _ Hau Hc Hl) | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc)
      as (-> & _ & _ & _ & He).
    exact (He Hau Hl).
  - (* reading_field_rule *)
    rename H into Has, H0 into Hac, H1 into Hl.
    apply W3P.P_any_source in Has as [Has | Has];
      [ exact (reading_field_rule _ _ _ HS _ _ _ Has Hac Hl)
      | rewrite (Hacc _ _ _ Hfac Has) in Hl; discriminate Hl ].
  - (* field_used_any_usage *)
    rename H into Hc.
    destruct Hc as [Hc | Hc];
      [ eapply (field_used_any_usage _ _ _ HS); eassumption | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (_ & (y & Hy) & _).
    eapply (field_used_any_usage _ _ _ HS _ _ y Hy); eassumption.
  - (* field_used_usage *)
    rename H into Hc.
    destruct Hc as [Hc | Hc];
      [ eapply (field_used_usage _ _ _ HS); eassumption | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (_ & (y & Hy) & _).
    eapply (field_used_usage _ _ _ HS _ _ y _ _ Hy); eassumption.
  - (* field_used_reading *)
    rename H into Hc.
    destruct Hc as [Hc | Hc];
      [ eapply (field_used_reading _ _ _ HS); eassumption | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (_ & (y & Hy) & _).
    eapply (field_used_reading _ _ _ HS _ _ y _ Hy); eassumption.
  - (* field_used_local_source *)
    rename H into Hc.
    destruct Hc as [Hc | Hc];
      [ eapply (field_used_local_source _ _ _ HS); eassumption | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (_ & (y & Hy) & _).
    eapply (field_used_local_source _ _ _ HS _ _ _ y _ Hy); eassumption.
Qed.

Lemma rebuilt_local_reads_used :
  local_reads_used is_local G S -> local_reads_used is_local rebuilt_graph P.
Proof.
  intros H base relation to_ Has Hac Hl.
  cbn [rebuilt_graph W3P.poison_graph g_accessor] in Hac.
  destruct Hac as [Hf Hac]. rewrite P_has_usage.
  apply W3P.P_any_source in Has as [Has | Has];
    [ exact (H _ _ _ Has Hac Hl)
    | rewrite (Hacc _ _ _ Hf Has) in Hl; discriminate Hl ].
Qed.

End Rebuilt.

(* ======================================================================== *)
(* The check                                                                *)
(* ======================================================================== *)

Section Spec.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Variable FF : facts.

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation consts := Node_all_constants.

Lemma rebuilt_poison_ok_spec :
  rebuilt_poison_ok is_local F T FF = true ->
  (∀ a u,
     s_usages S a u = true -> a ∈ U -> s_any_usage S consts = false ->
     s_usages S consts u = true)
  ∧ (∀ b relation,
       (b, relation, consts) ∈ f_constructor FF -> s_any_usage S b = true ->
       is_local relation = false -> s_any_usage S consts = true)
  ∧ (∀ i w,
       (consts, i, w) ∈ f_argument FF -> s_any_source P w = true ->
       s_any_usage S consts = true)
  ∧ (∀ c t f,
       (c, t, f) ∈ f_alias_if_any_source FF -> c ∈ U ->
       s_alias P t f = true)
  ∧ (∀ f i b,
       (f, i, b) ∈ f_argument FF -> f ∈ U -> s_has_usage P b = true)
  ∧ (∀ f i b,
       (f, i, b) ∈ f_argument FF -> b ∈ U -> s_any_usage P f = true)
  ∧ (∀ b relation f,
       (b, relation, f) ∈ f_constructor FF -> f ∈ U ->
       s_has_source P b = true)
  ∧ (∀ t relation b,
       (t, relation, b) ∈ f_accessor FF -> b ∈ U ->
       is_local relation = false).
Proof.
  unfold rebuilt_poison_ok. intros H.
  apply andb_true_iff in H as [H Hac]. apply andb_true_iff in H as [H Hc].
  apply andb_true_iff in H as [H Har]. apply andb_true_iff in H as [Hk Ha].
  rewrite forallb_forall in Ha, Har, Hc, Hac.
  assert (Hk' : s_any_usage S consts = false ->
                (∀ a u, (a, u) ∈ t_usages T -> a ∈ U ->
                        s_usages S consts u = true)
                ∧ (∀ b relation,
                     (b, relation, consts) ∈ f_constructor FF ->
                     s_any_usage S b = true -> is_local relation = false ->
                     False)
                ∧ (∀ i w,
                     (consts, i, w) ∈ f_argument FF ->
                     s_any_source P w = true -> False)).
  { intros Hn. unfold rebuilt_constants_ok in Hk.
    change (s_any_usage P consts) with (s_any_usage S consts) in Hk.
    rewrite Hn in Hk. cbn [orb] in Hk.
    apply andb_true_iff in Hk as [Hk Hka].
    apply andb_true_iff in Hk as [Hku Hkc].
    rewrite forallb_forall in Hku, Hkc, Hka.
    split; [ | split ].
    - intros a u Hin Hu. specialize (Hku _ Hin). cbv beta iota in Hku.
      rewrite (proj2 (mem_node_In _ _) Hu) in Hku. exact Hku.
    - intros b relation Hin Hb Hl. specialize (Hkc _ Hin).
      cbv beta iota in Hkc. rewrite node_eqb_refl in Hkc.
      change (s_any_usage P b) with (s_any_usage S b) in Hkc.
      rewrite Hb, Hl in Hkc. discriminate Hkc.
    - intros i w Hin Hw. specialize (Hka _ Hin). cbv beta iota in Hka.
      rewrite node_eqb_refl, Hw in Hka. discriminate Hka. }
  split; [ | split; [ | split; [ | split; [ | split; [ | split; [ | split ]
    ] ] ] ] ].
  - intros a u Hu Ha' Hn.
    exact (proj1 (Hk' Hn) a u (proj1 (mem_pair_In _ _ _) Hu) Ha').
  - intros b relation Hin Hb Hl.
    destruct (s_any_usage S consts) eqn:E; [ reflexivity | ].
    exfalso. exact (proj1 (proj2 (Hk' eq_refl)) _ _ Hin Hb Hl).
  - intros i w Hin Hw.
    destruct (s_any_usage S consts) eqn:E; [ reflexivity | ].
    exfalso. exact (proj2 (proj2 (Hk' eq_refl)) _ _ Hin Hw).
  - intros c t f Hin Hu. specialize (Ha _ Hin). cbv beta iota in Ha.
    rewrite (proj2 (mem_node_In _ _) Hu) in Ha. exact Ha.
  - intros f i b Hin Hu. specialize (Har _ Hin). cbv beta iota in Har.
    rewrite (proj2 (mem_node_In _ _) Hu) in Har.
    apply andb_true_iff in Har as [Har _]. exact Har.
  - intros f i b Hin Hu. specialize (Har _ Hin). cbv beta iota in Har.
    rewrite (proj2 (mem_node_In _ _) Hu) in Har.
    apply andb_true_iff in Har as [_ Har]. exact Har.
  - intros b relation f Hin Hu. specialize (Hc _ Hin). cbv beta iota in Hc.
    rewrite (proj2 (mem_node_In _ _) Hu) in Hc. exact Hc.
  - intros t relation b Hin Hu. specialize (Hac _ Hin). cbv beta iota in Hac.
    rewrite (proj2 (mem_node_In _ _) Hu) in Hac. cbn [andb negb] in Hac.
    destruct (is_local relation); [ discriminate Hac | reflexivity ].
Qed.

End Spec.

(* The facts of [F1], renamed, that pass [facts_poison_ok] are in
   [rebuilt_graph]. *)
Lemma rebuilt_graph_renamed (is_local : field -> bool)
    (r : list (node * node)) (F1 F : facts) (T : tables) :
  facts_poison_ok is_local F T (rename_facts r F1) = true ->
  graph_renamed r (graph_of_facts F1)
    (rebuilt_graph is_local F T (rename_facts r F1)).
Proof.
  intros H.
  destruct (W3P.facts_poison_graph is_local r F1 F T H)
    as (Ha & Hu & Hac & Hc & Har & Hp & Hpr & Haif & Hau & Has & Hasu & Hz).
  cbn [rebuilt_graph g_alias g_use g_accessor g_constructor g_argument
       g_parameter g_propagate g_alias_if_any_source g_any_usage
       g_any_source g_any_source_if_used g_zero_alloc_source].
  repeat split; intros.
  - exact (W3P.in_rename2 r (f_alias F1) _ _ H0).
  - exact (Ha _ _ H0).
  - exact (W3P.in_rename2 r (f_use F1) _ _ H0).
  - exact (Hu _ _ H0).
  - exact (W3P.in_rename3 r (f_accessor F1) _ _ _ H0).
  - exact (Hac _ _ _ H0).
  - exact (W3P.in_rename3 r (f_constructor F1) _ _ _ H0).
  - exact (Hc _ _ _ H0).
  - exact (W3P.in_rename3 r (f_argument F1) _ _ _ H0).
  - exact (Har _ _ _ H0).
  - exact (W3P.in_rename3 r (f_parameter F1) _ _ _ H0).
  - exact (Hp _ _ _ H0).
  - exact (W3P.in_rename_triple r (f_propagate F1) _ _ _ H0).
  - exact (Hpr _ _ _ H0).
  - exact (W3P.in_rename_triple r (f_alias_if_any_source F1) _ _ _ H0).
  - exact (Haif _ _ _ H0).
  - exact (in_map (renamed r) (f_any_usage F1) _ H0).
  - exact (Hau _ H0).
  - exact (in_map (renamed r) (f_any_source F1) _ H0).
  - exact (Has _ H0).
  - exact (W3P.in_rename2 r (f_any_source_if_used F1) _ _ H0).
  - exact (Hasu _ _ H0).
  - exact (in_map (renamed r) (f_zero_alloc_source F1) _ H0).
  - exact (Hz _ H0).
Qed.

(* ======================================================================== *)
(* The finer check                                                          *)
(* ======================================================================== *)

Theorem within_rebuilt : within_rebuilt_statement.
Proof.
  intros is_local r F1 F T Hw.
  unfold analysis_within in Hw. apply andb_true_iff in Hw as [Hu Hf].
  unfold analysis_within_rebuilt. rewrite Hf, andb_true_r.
  pose proof Hf as Hf'.
  unfold facts_poison_ok in Hf.
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf Haif].
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf Har].
  apply andb_true_iff in Hf as [Hf Hc]. apply andb_true_iff in Hf as [_ Hac].
  rewrite forallb_forall in Haif, Har, Hc.
  unfold unit_poison_ok in Hu.
  apply andb_true_iff in Hu as [Hu Hac0].
  apply andb_true_iff in Hu as [Hu Hc0].
  apply andb_true_iff in Hu as [Hu Har0].
  apply andb_true_iff in Hu as [Hall Ha0].
  rewrite forallb_forall in Ha0, Har0, Hc0, Hac0.
  unfold rebuilt_poison_ok.
  repeat (apply andb_true_iff; split).
  - unfold rebuilt_constants_ok. apply orb_true_iff. left. exact Hall.
  - apply forallb_forall. intros [[c t] f] Hin.
    specialize (Haif _ Hin). cbv beta iota in Haif.
    destruct (inb node_triple_eq_dec (c, t, f) (f_alias_if_any_source F))
      eqn:Ein.
    + exact (Ha0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Haif.
      destruct (mem_node c (unused_nodes F T)) eqn:Eu; [ | reflexivity ].
      rewrite (W3P.P_any_source_U F T c (proj1 (mem_node_In _ _) Eu))
        in Haif.
      exact Haif.
  - apply forallb_forall. intros [[f i] w] Hin.
    specialize (Har _ Hin). cbv beta iota in Har.
    destruct (inb node_nat_node_eq_dec (f, i, w) (f_argument F)) eqn:Ein.
    + exact (Har0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Har.
      destruct (W3P.poison_argument_spec F T _ _ _ Har) as (-> & _ & Hw & _).
      rewrite Hw, orb_true_r. cbn [andb].
      apply orb_true_iff. right. exact Hall.
  - apply forallb_forall. intros [[b relation] f] Hin.
    specialize (Hc _ Hin). cbv beta iota in Hc.
    destruct (inb node_field_node_eq_dec (b, relation, f) (f_constructor F))
      eqn:Ein.
    + exact (Hc0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Hc.
      destruct (W3P.poison_constructor_spec is_local F T _ _ _ Hc)
        as (_ & _ & _ & Hs & _).
      rewrite Hs, orb_true_r. reflexivity.
  - apply forallb_forall. intros [[t relation] b] Hin.
    exact (Hac0 _ (list_within_In _ _ _ Hac _ Hin)).
Qed.

(* ======================================================================== *)
(* The tables of the first rebuilt unit                                     *)
(* ======================================================================== *)

Theorem rebuilt_closed : rebuilt_closed_statement.
Proof.
  intros is_local r F1 F T Hw Hc Hl.
  unfold analysis_within_rebuilt in Hw. apply andb_true_iff in Hw as [Hu Hf].
  destruct (rebuilt_poison_ok_spec is_local F T _ Hu)
    as (Hcu & Hcc & Hca & Haias & Harf & Harb & Hcons & Hacc).
  pose proof (rebuilt_graph_renamed is_local r F1 F T Hf) as Hg.
  pose proof (pull_tables_pulls r (poisoned_tables F T)) as Hp.
  pose proof (check_closed_sound is_local _ _ Hc) as HS.
  split.
  - exact (closed_renamed r is_local _ _ _ _ Hp Hg
             (rebuilt_closed_graph is_local F T _ HS Haias Harf Harb Hcons
                Hacc Hcu Hcc Hca)).
  - exact (local_reads_used_renamed r is_local _ _ _ _ Hp Hg
             (rebuilt_local_reads_used is_local F T _ Hacc
                (FlambdaReaperLocalFieldsProofs.check_local_reads_used_sound
                   is_local _ _ Hl))).
Qed.

Theorem rebuilt_used_reach_covered : rebuilt_used_reach_covered_statement.
Proof.
  intros is_local r F1 F T e Hok Hw.
  unfold analysis_within_rebuilt in Hw. apply andb_true_iff in Hw as [_ Hf].
  pose proof (W3P.facts_poison_graph is_local r F1 F T Hf) as Hg.
  destruct Hg as (_ & _ & _ & Hc & _ & _ & _ & _ & _ & Has & _).
  cbn [graph_of_facts W3P.poison_graph g_constructor g_any_source] in Hc, Has.
  assert (Hc' : ∀ a f b, is_real_field f = false ->
                (a, f, b) ∈ f_constructor F1 ->
                (renamed r a, f, renamed r b) ∈ f_constructor F).
  { intros a f b Hf' Hin. destruct (Hc a f b Hin) as [H | H]; [ exact H | ].
    unfold poison_constructor_ok in H. rewrite Hf' in H.
    rewrite !andb_false_r, andb_false_l in H. discriminate H. }
  set (T' := poisoned_tables F T).
  assert (Tas : ∀ a, a ∈ t_any_source (pull_tables r T') ->
                     renamed r a ∈ t_any_source T')
    by (intros a; apply in_pull_node).
  assert (Tso : ∀ a b, (a, b) ∈ t_sources (pull_tables r T') ->
                       (renamed r a, renamed r b) ∈ t_sources T')
    by (intros a b; apply in_pull_pair).
  assert (Thu : ∀ a, a ∈ t_has_usage (pull_tables r T') ->
                     renamed r a ∈ t_has_usage T')
    by (intros a; apply in_pull_node).
  pose proof (fun id => renamed_code_id r e id Hok) as Hcid.
  apply used_reach_covered_of.
  - intros b f id Hf' Hu H.
    apply (W3P.flow_reach2_used F T b f id Hu).
    exact (flow_reach2_ren r F1 F _ T' Hc' Has Hcid Tas Tso b f id
             (renamed_variable r e f Hok Hf') H).
  - intros id H. apply (W3P.over_reach_used F T id).
    exact (over_reach_ren r F1 F _ T' Hc' Hcid Thu id H).
  - intros id H. apply (W3P.rem_reach_used F T id).
    exact (rem_reach_ren r F1 F _ T' Hc' Has Hcid Tas Tso Thu id H).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem rebuilt_flow3_refines_cc :
  rebuilt_flow3_refines_cc_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hfrag Hclosed Hlrs Hfrag1 Hok Hw Hcalls Hcheck.
  destruct (rebuilt_closed is_local r _ _ T Hw Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (tables_flow3_refines_cc flag is_local u e T _ cannot_change
           dominated to_unbox pdc nr Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1
           Hcalls (rebuilt_used_reach_covered is_local r _ _ T e Hok
              Hw) Hcheck).
Qed.

Theorem rebuilt_flow3_observably_local :
  rebuilt_flow3_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuilt_flow3_refines_cc flag is_local u e T cannot_change
              dominated to_unbox pdc nr r Hslots Hfrag Hclosed Hlrs Hfrag1
              Hok Hw Hcalls Hcheck)).
Qed.

Theorem rebuilt_flow3_refines_observably :
  rebuilt_flow3_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (rebuilt_flow3_observably_local flag is_local u e T
           cannot_change
           dominated to_unbox pdc nr r Hslots Hfrag Hany Hrk Hwf Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hok Hw Hcalls Hcheck).
Qed.

Theorem rebuilt_never_refines_cc :
  rebuilt_never_refines_cc_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hfrag Hclosed Hlrs Hfrag1 Hok Hw Hcalls Hcheck.
  destruct (rebuilt_closed is_local r _ _ T Hw Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (tables_never_refines_cc flag is_local u e T _ cannot_change
           dominated to_unbox pdc Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1
           Hcalls (rebuilt_used_reach_covered is_local r _ _ T e Hok
              Hw) Hcheck).
Qed.

Theorem rebuilt_never_observably_local :
  rebuilt_never_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (rebuilt_never_refines_cc flag is_local u e T cannot_change
              dominated to_unbox pdc r Hslots Hfrag Hclosed Hlrs Hfrag1
              Hok Hw Hcalls Hcheck)).
Qed.

Theorem rebuilt_never_refines_observably :
  rebuilt_never_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (rebuilt_never_observably_local flag is_local u e T
           cannot_change
           dominated to_unbox pdc r Hslots Hfrag Hany Hrk Hwf Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hok Hw Hcalls Hcheck).
Qed.

(* ======================================================================== *)
(* The plain class                                                          *)
(* ======================================================================== *)

Theorem plain_unit_poison_reads : plain_unit_poison_reads_statement.
Proof.
  intros flag u e T pdc Hpu Hpr HL Hcu.
  exact (W6PP.plain_unit_poison_reads_sim flag u e T pdc Hpu Hpr HL Hcu).
Qed.

(* [facts_poison_ok] is [facts_within_poison] with the solution's side of
   the poison facts. *)
Lemma facts_poison_of_within (is_local : field -> bool) (F : facts)
    (T : tables) (FF : facts) :
  facts_within_poison F T FF = true ->
  poison_sites_met is_local F T FF = true ->
  facts_poison_ok is_local F T FF = true.
Proof.
  intros Hw Hp. unfold facts_within_poison in Hw.
  unfold poison_sites_met in Hp. unfold facts_poison_ok.
  repeat rewrite andb_true_iff in Hw. repeat rewrite andb_true_iff in Hp.
  destruct Hw as (((((((((((H1 & H2) & H3) & _) & _) & H6) & H7) & H8) & H9)
                     & H10) & H11) & H12).
  destruct Hp as [Hc Ha].
  rewrite H1, H2, H3, Hc, Ha, H6, H7, H8, H9, H10, H11, H12. reflexivity.
Qed.

Lemma renamed_unmade (r : list (node * node)) (n : node) :
  keys_made r -> (∀ m, n <> Node_made m) -> renamed r n = n.
Proof.
  intros Hk Hn. unfold renamed.
  destruct (find (fun p => node_eqb (fst p) n) r) as [[a b] | ] eqn:E;
    [ | reflexivity ].
  apply find_some in E as [Hin Heq]. cbn [fst] in Heq.
  apply node_eqb_eq in Heq. subst a.
  destruct (Hk _ Hin) as (m & Hm). cbn [fst] in Hm.
  exfalso. exact (Hn m Hm).
Qed.

(* Where the callees of the aliases on any source of [F1] have a use, the
   condition of [rebuilt_poison_ok] on them holds of [F1] renamed. *)
Lemma aliases_of_callees (r : list (node * node)) (F1 F : facts)
    (T : tables) :
  keys_made r -> callees_used T F1 = true ->
  forallb
    (fun '(c, t, f) =>
       negb (mem_node c (unused_nodes F T))
       || s_alias (solution_of_tables (poisoned_tables F T)) t f)
    (f_alias_if_any_source (rename_facts r F1))
  = true.
Proof.
  intros Hk Hc. unfold callees_used in Hc. rewrite forallb_forall in Hc.
  apply forallb_forall. intros [[c t] f] Hin.
  cbn [rename_facts f_alias_if_any_source] in Hin.
  apply in_map_iff in Hin as ([[c0 t0] f0] & Heq & Hin0).
  injection Heq as <- <- <-.
  specialize (Hc _ Hin0). cbv beta iota in Hc.
  assert (Hm : ∀ m, c0 <> Node_made m)
    by (intros m ->; discriminate Hc).
  assert (Hu : mem_node c0 (t_has_usage T) = true)
    by (destruct c0; try (exfalso; exact (Hm _ eq_refl)); exact Hc).
  rewrite (renamed_unmade r c0 Hk Hm).
  destruct (mem_node c0 (unused_nodes F T)) eqn:E; [ | reflexivity ].
  exfalso. exact (W3P.not_unused F T c0 Hu (proj1 (mem_node_In _ _) E)).
Qed.

(* [rebuilt_poison_ok] from [unit_poison_reads_ok], [facts_poison_ok] and
   the condition on the aliases on any source. *)
Lemma rebuilt_of_reads (is_local : field -> bool) (F : facts) (T : tables)
    (FF : facts) :
  unit_poison_reads_ok is_local F T = true ->
  facts_poison_ok is_local F T FF = true ->
  forallb
    (fun '(c, t, f) =>
       negb (mem_node c (unused_nodes F T))
       || s_alias (solution_of_tables (poisoned_tables F T)) t f)
    (f_alias_if_any_source FF)
  = true ->
  rebuilt_poison_ok is_local F T FF = true.
Proof.
  intros Hu Hf Hal.
  unfold facts_poison_ok in Hf.
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf Har].
  apply andb_true_iff in Hf as [Hf Hc]. apply andb_true_iff in Hf as [_ Hac].
  rewrite forallb_forall in Har, Hc.
  unfold unit_poison_reads_ok in Hu.
  apply andb_true_iff in Hu as [Hu Hac0].
  apply andb_true_iff in Hu as [Hu Hc0].
  apply andb_true_iff in Hu as [Hall Har0].
  rewrite forallb_forall in Har0, Hc0, Hac0.
  unfold rebuilt_poison_ok.
  repeat (apply andb_true_iff; split).
  - unfold rebuilt_constants_ok. apply orb_true_iff. left. exact Hall.
  - exact Hal.
  - apply forallb_forall. intros [[f i] w] Hin.
    specialize (Har _ Hin). cbv beta iota in Har.
    destruct (inb node_nat_node_eq_dec (f, i, w) (f_argument F)) eqn:Ein.
    + exact (Har0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Har.
      destruct (W3P.poison_argument_spec F T _ _ _ Har) as (-> & _ & Hw & _).
      rewrite Hw, orb_true_r. cbn [andb].
      apply orb_true_iff. right. exact Hall.
  - apply forallb_forall. intros [[b relation] f] Hin.
    specialize (Hc _ Hin). cbv beta iota in Hc.
    destruct (inb node_field_node_eq_dec (b, relation, f) (f_constructor F))
      eqn:Ein.
    + exact (Hc0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Hc.
      destruct (W3P.poison_constructor_spec is_local F T _ _ _ Hc)
        as (_ & _ & _ & Hs & _).
      rewrite Hs, orb_true_r. reflexivity.
  - apply forallb_forall. intros [[t relation] b] Hin.
    exact (Hac0 _ (list_within_In _ _ _ Hac _ Hin)).
Qed.

Theorem plain_analysis_within_rebuilt :
  plain_analysis_within_rebuilt_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hco HL Hcu Hcal.
  pose proof (W6PP.plain_unit_poison_reads_sim flag u e T pdc Hpu Hpr HL Hcu)
    as Hreads.
  destruct (plain_unit_facts flag (fun _ => false) u e T cannot_change pdc
              False (args_kept (traverse_unit flag u e) (solution_of_tables T))
              (fun en ap H => eq_ind_r (fun l => Forall2 (arg_le False) l
                                                    (ap_args ap))
                                (forall2_arg_le_refl False (ap_args ap))
                                (rebuild_arguments_kept _ _ en ap H))
              Hco Hpu Hcc Hpr (proj1 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hok).
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  pose proof (aliases_of_callees r _ (traverse_unit flag u e) T Hk Hcal)
    as Hal.
  rewrite HF1 in Hal |- *. rewrite HF in HL, Hreads, Hal |- *.
  assert (Hfp : facts_poison_ok (fun _ => false) (facts_of_list L) T
                  (rename_facts r (facts_of_list L1)) = true).
  { apply facts_poison_of_within.
    - exact (facts_within_eq (fun _ => false) T _ L1 L r False eq_refl
               (FlambdaReaperSolutionProofs.check_closed_sound _ _ T
                  (proj1 HL))
               Hok).
    - exact (sites_met_from T L1 L r HL Hok). }
  unfold analysis_within_rebuilt. rewrite Hfp, andb_true_r.
  exact (rebuilt_of_reads _ _ T _ Hreads Hfp Hal).
Qed.

Ltac finish_w6 :=
  first
    [ assumption
    | exact W5P.no_local_slots
    | left; intros; reflexivity
    | match goal with
      | H : least_solution _ _ _ |- check_closed _ _ _ = true =>
        exact (proj1 H)
      end ].

Theorem plain_rebuilt_flow3_refines_cc :
  plain_rebuilt_flow3_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_rebuilt flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (rebuilt_flow3_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w6.
Qed.

Theorem plain_rebuilt_flow3_observably_local :
  plain_rebuilt_flow3_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_rebuilt flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (rebuilt_flow3_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w6.
Qed.

Theorem plain_rebuilt_flow3_refines_observably :
  plain_rebuilt_flow3_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_rebuilt flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (rebuilt_flow3_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w6.
Qed.

Theorem plain_rebuilt_never_refines_cc :
  plain_rebuilt_never_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_rebuilt flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (rebuilt_never_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w6.
Qed.

Theorem plain_rebuilt_never_observably_local :
  plain_rebuilt_never_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_rebuilt flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (rebuilt_never_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w6.
Qed.

Theorem plain_rebuilt_never_refines_observably :
  plain_rebuilt_never_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_rebuilt flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (rebuilt_never_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w6.
Qed.

(* ======================================================================== *)
(* Examples                                                                 *)
(* ======================================================================== *)

Theorem auto_rebuilt_example : auto_rebuilt_example_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  exact (proj2 (proj2 (proj2 (proj2 (proj2 W5P.auto_dead_call))))).
Qed.

Theorem constants_rebuilt_example : constants_rebuilt_example_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  exact (proj2 (proj2 (proj2 (proj2 (proj2 W5P.unused_constants))))).
Qed.

Theorem dead_read : dead_read_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    DeadReadExample.facts 40); vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  intros r. unfold analysis_within_rebuilt, rebuilt_poison_ok,
    rebuilt_constants_ok.
  match goal with
  | |- context [forallb ?f (t_usages ?T)] =>
    replace (forallb f (t_usages T)) with false by (vm_compute; reflexivity)
  end.
  match goal with
  | |- context [s_any_usage ?P Node_all_constants] =>
    replace (s_any_usage P Node_all_constants) with false
      by (vm_compute; reflexivity)
  end.
  reflexivity.
Qed.

Lemma auto_args_poison_rejected :
  unit_poison_ok (fun _ => false) AutoArgsExample.facts
    AutoArgsExample.tables
  = false.
Proof. vm_compute. reflexivity. Qed.

Theorem auto_args_example : auto_args_example_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split.
  { intros id Hid. apply among_In in Hid. vm_compute in Hid.
    destruct Hid as [<- | [<- | []]]; vm_compute; reflexivity. }
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    AutoArgsExample.facts 60); vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ exact auto_args_poison_rejected | ].
  split.
  { intros r. unfold analysis_within. rewrite auto_args_poison_rejected.
    reflexivity. }
  split; vm_compute; reflexivity.
Qed.
