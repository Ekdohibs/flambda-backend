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

(* The tables [read_tables] of FlambdaReaperUnboxingRefinesWithin9Spec.v
   closed on the facts of the first rebuilt unit, renamed, where
   [read_poison_ok] holds. Nothing here needs review.

   The proof of FlambdaReaperUnboxingRefinesWithin8PoisonProofs.v with
   [read_tables] in place of [reached_tables]: the four rules that alias
   the reader of a field to a constant given to the field as poison ask
   the reader a constant only with the usage or the source by which the
   base read reaches the block, which [asked_read] reads
   ([asked_read_usage], [asked_read_local_usage], [asked_read_source],
   [asked_read_local_source]). *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperLocalFieldsSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithin6Spec
  FlambdaReaperUnboxingRefinesWithin7Spec
  FlambdaReaperUnboxingRefinesWithin8Spec
  FlambdaReaperUnboxingRefinesWithin9Spec.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin6Proofs
  FlambdaReaperUnboxingRefinesWithin7PoisonProofs
  FlambdaReaperUnboxingRefinesWithin8PoisonProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation P_alias := P_alias (only parsing).
  Abbreviation P_any_source := P_any_source (only parsing).
  Abbreviation P_has_source := P_has_source (only parsing).
  Abbreviation P_any_source_false := P_any_source_false (only parsing).
  Abbreviation poison_graph := poison_graph (only parsing).
  Abbreviation poison_constructor_spec :=
    poison_constructor_spec (only parsing).
  Abbreviation poison_argument_spec := poison_argument_spec (only parsing).
  Abbreviation unused_has_usage := unused_has_usage (only parsing).
  Abbreviation unused_alias := unused_alias (only parsing).
  Abbreviation unused_any_usage := unused_any_usage (only parsing).
  Abbreviation unused_accessor := unused_accessor (only parsing).
  Abbreviation unused_use := unused_use (only parsing).
  Abbreviation P_alias_S := P_alias_S (only parsing).
  Abbreviation P_alias_U := P_alias_U (only parsing).
End W3P.
Module W6P.
  Import FlambdaReaperUnboxingRefinesWithin6Proofs.
  Abbreviation rebuilt_graph := rebuilt_graph (only parsing).
End W6P.
Module W8PP.
  Import FlambdaReaperUnboxingRefinesWithin8PoisonProofs.
  Abbreviation in_reached := in_reached (only parsing).
  Abbreviation P_alias_U := P_alias_U (only parsing).
End W8PP.

Section Read.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Variable FF : facts.

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P0 := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation P := (solution_of_tables (read_tables is_local F T FF)).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation N := (read_unused is_local F T FF).
Local Abbreviation G := (graph_of_facts F).
Local Abbreviation RG := (W6P.rebuilt_graph is_local F T FF).
Local Abbreviation consts := Node_all_constants.

Lemma in_read (n : node) :
  n ∈ N <-> n ∈ U ∧ asked_read is_local F T FF n = true.
Proof. unfold read_unused. rewrite filter_In. reflexivity. Qed.

(* The rules that may ask a node aliased to the constants. *)
Lemma asked_alias (t f : node) :
  (t, f) ∈ f_alias FF -> f = consts -> asked_read is_local F T FF t = true.
Proof.
  intros H ->. unfold asked_read. rewrite !orb_true_iff.
  left; left; left; left. apply existsb_exists. exists (t, consts).
  split; [ exact H | ]. rewrite !node_eqb_refl. reflexivity.
Qed.

Lemma asked_propagate (i t f : node) :
  (i, t, f) ∈ f_propagate FF -> f = consts ->
  asked_read is_local F T FF t = true.
Proof.
  intros H ->. unfold asked_read. rewrite !orb_true_iff.
  left; left; left; right. apply existsb_exists. exists (i, t, consts).
  split; [ exact H | ]. rewrite !node_eqb_refl. reflexivity.
Qed.

Lemma asked_aias (c t f : node) :
  (c, t, f) ∈ f_alias_if_any_source FF -> f = consts ->
  asked_read is_local F T FF t = true.
Proof.
  intros H ->. unfold asked_read. rewrite !orb_true_iff.
  left; left; right. apply existsb_exists. exists (c, t, consts).
  split; [ exact H | ]. rewrite !node_eqb_refl. reflexivity.
Qed.

(* The reader of a field given a constant, by the usage or the source by
   which the base read reaches the block. *)
Lemma asked_read_of (t : node) (relation : field) (base b : node) :
  (t, relation, base) ∈ f_accessor FF ->
  (b, relation, consts) ∈ f_constructor FF ->
  (s_usages S b base && negb (s_any_usage S b))
  || (s_sources S base b
      && negb (s_any_source (solution_of_tables (poisoned_tables F T))
                 base))
  || (is_local relation && (s_usages S b base || s_sources S base b))
  = true ->
  asked_read is_local F T FF t = true.
Proof.
  intros H Hc Hr. unfold asked_read. rewrite !orb_true_iff.
  left; right. apply existsb_exists. exists (t, relation, base).
  split; [ exact H | ]. rewrite node_eqb_refl. cbn [andb].
  apply existsb_exists. exists (b, relation, consts).
  split; [ exact Hc | ]. rewrite node_eqb_refl, andb_true_r.
  unfold field_eqb. destruct (field_eq_dec relation relation);
    [ exact Hr | contradiction ].
Qed.

Lemma asked_read_usage (t : node) (relation : field) (base b : node) :
  (t, relation, base) ∈ f_accessor FF ->
  (b, relation, consts) ∈ f_constructor FF ->
  s_usages S b base = true -> s_any_usage S b = false ->
  asked_read is_local F T FF t = true.
Proof.
  intros H Hc Hu Hn. apply (asked_read_of t relation base b H Hc).
  rewrite Hu, Hn. reflexivity.
Qed.

Lemma asked_read_local_usage (t : node) (relation : field) (base b : node) :
  (t, relation, base) ∈ f_accessor FF ->
  (b, relation, consts) ∈ f_constructor FF ->
  is_local relation = true -> s_usages S b base = true ->
  asked_read is_local F T FF t = true.
Proof.
  intros H Hc Hl Hu. apply (asked_read_of t relation base b H Hc).
  rewrite Hl, Hu, !orb_true_r. reflexivity.
Qed.

Lemma asked_read_source (t : node) (relation : field) (base b : node) :
  (t, relation, base) ∈ f_accessor FF ->
  (b, relation, consts) ∈ f_constructor FF ->
  s_sources S base b = true -> s_any_source P base = false ->
  asked_read is_local F T FF t = true.
Proof.
  intros H Hc Hs Hn. apply (asked_read_of t relation base b H Hc).
  change (s_any_source (solution_of_tables (poisoned_tables F T)) base)
    with (s_any_source P base).
  rewrite Hs, Hn, !orb_true_r. cbn [andb negb orb].
  destruct (s_usages S b base && negb (s_any_usage S b)); reflexivity.
Qed.

Lemma asked_read_local_source (t : node) (relation : field) (base b : node) :
  (t, relation, base) ∈ f_accessor FF ->
  (b, relation, consts) ∈ f_constructor FF ->
  is_local relation = true -> s_sources S base b = true ->
  asked_read is_local F T FF t = true.
Proof.
  intros H Hc Hl Hs. apply (asked_read_of t relation base b H Hc).
  rewrite Hl, Hs, !orb_true_r. reflexivity.
Qed.

Lemma asked_param_usage (b : node) (i : nat) (t w : node) :
  (b, i, t) ∈ f_parameter FF -> (consts, i, w) ∈ f_argument FF ->
  s_usages S b w = true -> s_any_usage S b = false ->
  asked_read is_local F T FF t = true.
Proof.
  intros H Ha Hu Hn. unfold asked_read. rewrite !orb_true_iff.
  right. apply existsb_exists. exists (b, i, t).
  split; [ exact H | ]. rewrite node_eqb_refl. cbn [andb].
  apply existsb_exists. exists (consts, i, w).
  split; [ exact Ha | ]. rewrite node_eqb_refl, Nat.eqb_refl, Hu, Hn.
  reflexivity.
Qed.

Lemma asked_param_source (b : node) (i : nat) (t w : node) :
  (b, i, t) ∈ f_parameter FF -> (consts, i, w) ∈ f_argument FF ->
  s_sources S w b = true -> s_any_source P w = false ->
  asked_read is_local F T FF t = true.
Proof.
  intros H Ha Hs Hn. unfold asked_read. rewrite !orb_true_iff.
  right. apply existsb_exists. exists (b, i, t).
  split; [ exact H | ]. rewrite node_eqb_refl. cbn [andb].
  apply existsb_exists. exists (consts, i, w).
  split; [ exact Ha | ].
  change (s_any_source (solution_of_tables (poisoned_tables F T)) w)
    with (s_any_source P w).
  rewrite node_eqb_refl, Nat.eqb_refl, Hs, Hn.
  destruct (s_usages S b w && negb (s_any_usage S b)); reflexivity.
Qed.

Lemma P_alias (t f : node) :
  s_alias P t f = true <-> s_alias S t f = true ∨ (f = consts ∧ t ∈ N).
Proof.
  cbn [solution_of_tables s_alias read_tables t_alias].
  rewrite !mem_pair_In, in_app_iff, in_map_iff. split.
  - intros [H | (n & Heq & Hn)]; [ left; exact H | right ].
    injection Heq as -> ->. split; [ reflexivity | exact Hn ].
  - intros [H | [-> Hn]]; [ left; exact H | right ].
    exists t. split; [ reflexivity | exact Hn ].
Qed.

Lemma P_alias_U (t f : node) :
  s_alias P t f = true -> s_alias S t f = true ∨ (f = consts ∧ t ∈ U).
Proof.
  intros H. apply P_alias in H as [H | [-> Hn]]; [ left; exact H | right ].
  split; [ reflexivity | exact (proj1 (proj1 (in_read t) Hn)) ].
Qed.

Lemma P_alias_S (t f : node) : s_alias S t f = true -> s_alias P t f = true.
Proof. intros H. apply P_alias. left. exact H. Qed.

(* An alias of [poisoned_tables] that a rule on the facts of [FF] asks is
   one of [read_tables]. *)
Lemma of_P0 (t f : node) :
  (f = consts -> asked_read is_local F T FF t = true) ->
  s_alias P0 t f = true -> s_alias P t f = true.
Proof.
  intros Ht H. apply W3P.P_alias in H as [H | [-> Hu]]; apply P_alias;
    [ left; exact H | right ].
  split; [ reflexivity | apply in_read; split; [ exact Hu | ] ].
  exact (Ht eq_refl).
Qed.

Lemma P_any_source (n : node) :
  s_any_source P n = true <-> s_any_source S n = true ∨ n ∈ U.
Proof. exact (W3P.P_any_source F T n). Qed.

Lemma P_has_source (n : node) :
  s_has_source P n = true <-> s_has_source S n = true ∨ n ∈ U.
Proof. exact (W3P.P_has_source F T n). Qed.

Lemma P_any_source_false (n : node) :
  s_any_source P n = false -> s_any_source S n = false ∧ ~ n ∈ U.
Proof. exact (W3P.P_any_source_false F T n). Qed.

Lemma P_any_source_S (n : node) :
  s_any_source S n = true -> s_any_source P n = true.
Proof. intros H. apply P_any_source. left. exact H. Qed.

Lemma P_any_source_U (n : node) : n ∈ U -> s_any_source P n = true.
Proof. intros H. apply P_any_source. right. exact H. Qed.

Lemma P_has_source_S (n : node) :
  s_has_source S n = true -> s_has_source P n = true.
Proof. intros H. apply P_has_source. left. exact H. Qed.

Lemma P_has_source_U (n : node) : n ∈ U -> s_has_source P n = true.
Proof. intros H. apply P_has_source. right. exact H. Qed.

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

Lemma P0_any_usage (n : node) : s_any_usage P0 n = s_any_usage S n.
Proof. reflexivity. Qed.

Lemma P0_has_usage (n : node) : s_has_usage P0 n = s_has_usage S n.
Proof. reflexivity. Qed.

Lemma P0_usages (a b : node) : s_usages P0 a b = s_usages S a b.
Proof. reflexivity. Qed.

Lemma P0_sources (a b : node) : s_sources P0 a b = s_sources S a b.
Proof. reflexivity. Qed.

Lemma P0_reading_field (f : field) (n : node) :
  s_reading_field P0 f n = s_reading_field S f n.
Proof. reflexivity. Qed.

Lemma P0_escaping_field (f : field) (n : node) :
  s_escaping_field P0 f n = s_escaping_field S f n.
Proof. reflexivity. Qed.

Lemma P0_field_used (n : node) (f : field) :
  s_field_used P0 n f = s_field_used S n f.
Proof. reflexivity. Qed.

Hypothesis HS : closed is_local G S.

(* What [read_poison_ok] says of the facts of [FF]. *)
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
  s_usages S a u = true -> a ∈ N -> s_any_usage S consts = false ->
  s_usages S consts u = true.
Hypothesis Hcc : ∀ b relation,
  (b, relation, consts) ∈ f_constructor FF -> s_any_usage S b = true ->
  is_local relation = false -> s_any_usage S consts = true.
Hypothesis Hca : ∀ i w,
  (consts, i, w) ∈ f_argument FF -> s_any_source P w = true ->
  s_any_usage S consts = true.

Lemma read_closed_graph : closed is_local RG P.
Proof.
  split; cbn [W6P.rebuilt_graph W3P.poison_graph g_alias g_use g_accessor
              g_constructor g_argument g_parameter g_propagate
              g_alias_if_any_source g_any_usage g_any_source
              g_any_source_if_used g_zero_alloc_source];
    intros;
    rewrite ?P_any_usage, ?P_has_usage, ?P_usages, ?P_sources,
      ?P_reading_field, ?P_escaping_field, ?P_field_used,
      ?P0_any_usage, ?P0_has_usage, ?P0_usages, ?P0_sources,
      ?P0_reading_field, ?P0_escaping_field, ?P0_field_used in *;
    repeat match goal with
      | H : In _ (f_alias FF) ∧ _ |- _ => destruct H as [Hfal H]
      | H : In _ (f_use FF) ∧ _ |- _ => destruct H as [_ H]
      | H : In _ (f_accessor FF) ∧ _ |- _ => destruct H as [Hfac H]
      | H : In _ (f_constructor FF) ∧ _ |- _ => destruct H as [Hfco H]
      | H : In _ (f_argument FF) ∧ _ |- _ => destruct H as [Hfar H]
      | H : In _ (f_parameter FF) ∧ _ |- _ => destruct H as [Hfpa H]
      | H : In _ (f_propagate FF) ∧ _ |- _ => destruct H as [Hfpr H]
      | H : In _ (f_alias_if_any_source FF) ∧ _ |- _ =>
        destruct H as [Hfai H]
      | H : In _ (f_any_usage FF) ∧ _ |- _ => destruct H as [_ H]
      | H : In _ (f_any_source FF) ∧ _ |- _ => destruct H as [_ H]
      | H : In _ (f_any_source_if_used FF) ∧ _ |- _ => destruct H as [_ H]
      | H : In _ (f_zero_alloc_source FF) ∧ _ |- _ => destruct H as [_ H]
      end.
  - (* alias_input *)
    match goal with H : _ ∨ _ |- _ => destruct H as [H | H] end;
      [ apply P_alias_S; exact (alias_input _ _ _ HS _ _ H)
      | exact (of_P0 _ _ (asked_alias _ _ Hfal) H) ].
  - (* alias_propagate *)
    match goal with H : _ ∨ _ |- _ => destruct H as [H | H] end;
      [ apply P_alias_S; eapply (alias_propagate _ _ _ HS); eassumption
      | apply (of_P0 _ _ (asked_propagate _ _ _ Hfpr)); auto ].
  - (* alias_if_any_source *)
    rename H into Has, H0 into H.
    destruct H as [H | H];
      [ | exact (of_P0 _ _ (asked_aias _ _ _ Hfai) (H Has)) ].
    apply P_any_source in Has as [Has | Has];
      [ apply P_alias_S; exact (alias_if_any_source _ _ _ HS _ _ _ Has H)
      | exact (Haias _ _ _ Hfai Has) ].
  - (* alias_constructor_usage *)
    rename H into Hc, H0 into Hu, H1 into Ha, H2 into Hac.
    destruct Hc as [Hc | Hc];
      [ apply P_alias_S;
        exact (alias_constructor_usage _ _ _ HS _ _ _ _ _ Hc Hu Ha Hac) | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (-> & _ & Hp & _).
    exact (of_P0 _ _ (fun _ => asked_read_usage _ _ _ _ Hfac Hfco Hu Ha)
             (Hp _ _ Hac (or_introl (conj Hu Ha)))).
  - (* alias_local_constructor_usage *)
    rename H into Hl, H0 into Hc, H1 into Hu, H2 into Hac.
    destruct Hc as [Hc | Hc];
      [ apply P_alias_S;
        exact (alias_local_constructor_usage _ _ _ HS _ _ _ _ _ Hl Hc Hu Hac)
      | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (-> & _ & Hp & _).
    exact (of_P0 _ _
             (fun _ => asked_read_local_usage _ _ _ _ Hfac Hfco Hl Hu)
             (Hp _ _ Hac (or_intror (or_introl (conj Hl Hu))))).
  - (* alias_parameter_usage *)
    rename H into Hp, H0 into Hu, H1 into Ha, H2 into Har.
    destruct Har as [Har | Har];
      [ apply P_alias_S;
        exact (alias_parameter_usage _ _ _ HS _ _ _ _ _ Hp Hu Ha Har) | ].
    destruct (W3P.poison_argument_spec _ _ _ _ _ Har) as (-> & _ & _ & Hpar).
    exact (of_P0 _ _ (fun _ => asked_param_usage _ _ _ _ Hfpa Hfar Hu Ha)
             (Hpar _ _ Hp (or_introl (conj Hu Ha)))).
  - (* alias_accessor_source *)
    rename H into Hac, H0 into Hs, H1 into Ha, H2 into Hc.
    destruct Hc as [Hc | Hc];
      [ apply P_alias_S;
        exact (alias_accessor_source _ _ _ HS _ _ _ _ _ Hac Hs
                 (proj1 (P_any_source_false _ Ha)) Hc) | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (-> & _ & Hp & _).
    exact (of_P0 _ _ (fun _ => asked_read_source _ _ _ _ Hfac Hfco Hs Ha)
             (Hp _ _ Hac (or_intror (or_intror (or_introl (conj Hs Ha)))))).
  - (* alias_local_accessor_source *)
    rename H into Hl, H0 into Hac, H1 into Hs, H2 into Hc.
    destruct Hc as [Hc | Hc];
      [ apply P_alias_S;
        exact (alias_local_accessor_source _ _ _ HS _ _ _ _ _ Hl Hac Hs Hc)
      | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (-> & _ & Hp & _).
    exact (of_P0 _ _
             (fun _ => asked_read_local_source _ _ _ _ Hfac Hfco Hl Hs)
             (Hp _ _ Hac
                (or_intror (or_intror (or_intror (conj Hl Hs)))))).
  - (* alias_escaping_reading *)
    apply P_alias_S. eapply (alias_escaping_reading _ _ _ HS); eassumption.
  - (* alias_argument_source *)
    rename H into Har, H0 into Hs, H1 into Ha, H2 into Hp.
    destruct Har as [Har | Har];
      [ apply P_alias_S;
        exact (alias_argument_source _ _ _ HS _ _ _ _ _ Har Hs
                 (proj1 (P_any_source_false _ Ha)) Hp) | ].
    destruct (W3P.poison_argument_spec _ _ _ _ _ Har) as (-> & _ & _ & Hpar).
    exact (of_P0 _ _ (fun _ => asked_param_source _ _ _ _ Hfpa Hfar Hs Ha)
             (Hpar _ _ Hp (or_intror (conj Hs Ha)))).
  - (* has_usage_any *)
    eapply (has_usage_any _ _ _ HS); eassumption.
  - (* has_usage_alias *)
    rename H into Hh, H0 into Ha.
    apply P_alias_U in Ha as [Ha | [-> Hu]];
      [ exact (has_usage_alias _ _ _ HS _ _ Hh Ha)
      | rewrite (W3P.unused_has_usage _ _ _ Hu) in Hh; discriminate Hh ].
  - (* has_usage_accessor *)
    eapply (has_usage_accessor _ _ _ HS); eassumption.
  - (* has_usage_argument *)
    rename H into Hs, H0 into Har.
    destruct Har as [Har | Har].
    + apply P_has_source in Hs as [Hs | Hs];
        [ exact (has_usage_argument _ _ _ HS _ _ _ Hs Har)
        | exact (Harg_from _ _ _ Hfar Hs) ].
    + destruct (W3P.poison_argument_spec _ _ _ _ _ Har) as (_ & _ & Hu & _).
      exact Hu.
  - (* has_source_any *)
    rename H into Has.
    apply P_any_source in Has as [Has | Has];
      [ apply P_has_source_S; exact (has_source_any _ _ _ HS _ Has)
      | apply P_has_source_U; exact Has ].
  - (* has_source_alias *)
    rename H into Hs, H0 into Ha.
    apply P_alias_U in Ha as [Ha | [-> Hu]];
      [ | apply P_has_source_U; exact Hu ].
    apply P_has_source in Hs as [Hs | Hs];
      [ apply P_has_source_S; exact (has_source_alias _ _ _ HS _ _ Hs Ha)
      | apply P_has_source_U; exact (W3P.unused_alias _ _ _ HS _ _ Hs Ha) ].
  - (* has_source_constructor *)
    rename H into Hs, H0 into Hc.
    destruct Hc as [Hc | Hc].
    + apply P_has_source in Hs as [Hs | Hs];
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
    apply P_alias_U in Ha as [Ha | [-> Hu]];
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
    apply P_any_source in Has as [Has | Has];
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
    apply P_alias_U in Ha as [Ha | [-> Hu]];
      [ | apply P_any_source_U; exact Hu ].
    apply P_any_source in Has as [Has | Has];
      [ apply P_any_source_S; exact (any_source_alias _ _ _ HS _ _ Ha Has)
      | apply P_any_source_U; exact (W3P.unused_alias _ _ _ HS _ _ Has Ha) ].
  - (* any_source_parameter *)
    apply P_any_source_S. eapply (any_source_parameter _ _ _ HS);
      eassumption.
  - (* any_source_accessor *)
    rename H into Has, H0 into Hac, H1 into Hl.
    apply P_any_source in Has as [Has | Has];
      [ apply P_any_source_S;
        exact (any_source_accessor _ _ _ HS _ _ _ Has Hac Hl)
      | apply P_any_source_U;
        exact (W3P.unused_accessor _ _ _ HS _ _ _ Has Hac) ].
  - (* any_source_use *)
    rename H into Hs, H0 into Hu.
    destruct Hu as [Hu | [_ Hu]]; [ | exact (Hu Hs) ].
    apply P_has_source in Hs as [Hs | Hs];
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
    apply P_alias in Ha as [Ha | [-> Hn]];
      [ exact (usages_alias _ _ _ HS _ _ _ Hu Ha1 Ha Ha2)
      | exact (Hcu _ _ Hu Hn Ha2) ].
  - (* sources_constructor *)
    rename H into Hc, H0 into Ha.
    apply P_any_source_false in Ha as [Ha _].
    destruct Hc as [Hc | Hc];
      [ exact (sources_constructor _ _ _ HS _ _ _ Hc Ha) | ].
    destruct (W3P.poison_constructor_spec _ _ _ _ _ _ Hc) as (_ & (y & Hy) & _).
    exact (sources_constructor _ _ _ HS _ _ _ Hy Ha).
  - (* sources_parameter *)
    rename H into Hp, H0 into Ha.
    exact (sources_parameter _ _ _ HS _ _ _ Hp
             (proj1 (P_any_source_false _ Ha))).
  - (* sources_alias *)
    rename H into Hs, H0 into Ha1, H1 into Ha, H2 into Ha2.
    apply P_any_source_false in Ha1 as [Ha1 _].
    apply P_any_source_false in Ha2 as [Ha2 Hn2].
    apply P_alias_U in Ha as [Ha | [-> Hu]];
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
    apply P_any_source in Has as [Has | Has];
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

Lemma read_local_reads_used :
  local_reads_used is_local G S -> local_reads_used is_local RG P.
Proof.
  intros H base relation to_ Has Hac Hl.
  cbn [W6P.rebuilt_graph W3P.poison_graph g_accessor] in Hac.
  destruct Hac as [Hf Hac]. rewrite P_has_usage.
  apply P_any_source in Has as [Has | Has];
    [ exact (H _ _ _ Has Hac Hl)
    | rewrite (Hacc _ _ _ Hf Has) in Hl; discriminate Hl ].
Qed.

End Read.

Section Spec.

Variable is_local : field -> bool.
Variable F : facts.
Variable T : tables.
Variable FF : facts.

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation N := (read_unused is_local F T FF).
Local Abbreviation Q := (solution_of_tables (read_tables is_local F T FF)).
Local Abbreviation consts := Node_all_constants.

Lemma read_poison_ok_spec :
  read_poison_ok is_local F T FF = true ->
  (∀ a u,
     s_usages S a u = true -> a ∈ N -> s_any_usage S consts = false ->
     s_usages S consts u = true)
  ∧ (∀ b relation,
       (b, relation, consts) ∈ f_constructor FF -> s_any_usage S b = true ->
       is_local relation = false -> s_any_usage S consts = true)
  ∧ (∀ i w,
       (consts, i, w) ∈ f_argument FF -> s_any_source P w = true ->
       s_any_usage S consts = true)
  ∧ (∀ c t f,
       (c, t, f) ∈ f_alias_if_any_source FF -> c ∈ U ->
       s_alias Q t f = true)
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
  unfold read_poison_ok. intros H.
  apply andb_true_iff in H as [H Hac]. apply andb_true_iff in H as [H Hc].
  apply andb_true_iff in H as [H Har]. apply andb_true_iff in H as [Hk Ha].
  rewrite forallb_forall in Ha, Har, Hc, Hac.
  assert (Hk' : s_any_usage S consts = false ->
                (∀ a u, (a, u) ∈ t_usages T -> a ∈ N ->
                        s_usages S consts u = true)
                ∧ (∀ b relation,
                     (b, relation, consts) ∈ f_constructor FF ->
                     s_any_usage S b = true -> is_local relation = false ->
                     False)
                ∧ (∀ i w,
                     (consts, i, w) ∈ f_argument FF ->
                     s_any_source P w = true -> False)).
  { intros Hn. unfold read_constants_ok in Hk.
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

(* [asked_read] asks less than [asked_reached]. *)
Lemma asked_reached_of_read (is_local : field -> bool) (F : facts)
    (T : tables) (FF : facts) (n : node) :
  asked_read is_local F T FF n = true -> asked_reached F T FF n = true.
Proof.
  unfold asked_read, asked_reached. rewrite !orb_true_iff.
  intros [[[[H | H] | H] | H] | H];
    [ left; left; left; left; exact H | left; left; left; right; exact H
    | left; left; right; exact H | left; right | right; exact H ].
  apply existsb_exists in H as ([[t relation] base] & Hin & H).
  cbv beta iota in H. apply andb_true_iff in H as [Et H].
  apply existsb_exists. exists (t, relation, base). split; [ exact Hin | ].
  cbv beta iota. rewrite Et. cbn [andb].
  apply existsb_exists in H as ([[b relation'] f] & Hc & H).
  cbv beta iota in H.
  apply existsb_exists. exists (b, relation', f). split; [ exact Hc | ].
  cbv beta iota.
  apply andb_true_iff in H as [H _]. exact H.
Qed.

(* [reached_poison_ok] gives [read_poison_ok]. *)
Lemma read_of_reached (is_local : field -> bool) (F : facts) (T : tables)
    (FF : facts) :
  reached_poison_ok F T FF is_local = true ->
  read_poison_ok is_local F T FF = true.
Proof.
  unfold reached_poison_ok, read_poison_ok. intros H.
  apply andb_true_iff in H as [H Hac]. apply andb_true_iff in H as [H Hc].
  apply andb_true_iff in H as [H Har]. apply andb_true_iff in H as [Hk Ha].
  rewrite Hac, Hc, Har, !andb_true_r.
  apply andb_true_iff. split.
  - unfold reached_constants_ok in Hk. unfold read_constants_ok.
    apply orb_true_iff in Hk as [Hk | Hk];
      [ apply orb_true_iff; left; exact Hk | ].
    apply orb_true_iff. right.
    apply andb_true_iff in Hk as [Hk Hka]. apply andb_true_iff in Hk as
      [Hku Hkc].
    rewrite Hka, Hkc, !andb_true_r.
    rewrite forallb_forall in Hku |- *. intros [a u] Hin.
    specialize (Hku _ Hin). cbv beta iota in Hku |- *.
    destruct (mem_node a (read_unused is_local F T FF)) eqn:E;
      [ | reflexivity ].
    apply mem_node_In, in_read in E as [Ea Eb].
    assert (En : mem_node a (reached_unused F T FF) = true).
    { apply mem_node_In, W8PP.in_reached. split; [ exact Ea | ].
      exact (asked_reached_of_read is_local F T FF a Eb). }
    rewrite En in Hku. exact Hku.
  - rewrite forallb_forall in Ha |- *. intros [[c t] f] Hin.
    specialize (Ha _ Hin). cbv beta iota in Ha |- *.
    destruct (mem_node c (unused_nodes F T)) eqn:Ec; [ | reflexivity ].
    cbn [negb orb] in Ha |- *.
    apply W8PP.P_alias_U in Ha as [Ha | [-> Hu]];
      [ exact (of_P0 is_local F T FF t f
                 (asked_aias is_local F T FF c t f Hin)
                 (W3P.P_alias_S F T t f Ha)) | ].
    exact (of_P0 is_local F T FF t _ (asked_aias is_local F T FF c t _ Hin)
             (W3P.P_alias_U F T t Hu)).
Qed.

(* The reach reads no alias of the tables, where [read_tables] and
   [poisoned_tables] differ. *)
Lemma read_reach (is_local : field -> bool) (F : facts) (T : tables)
    (F1 FF : facts) (r : list (node * node)) (e : expr) :
  used_reach_covered F T F1 (pull_tables r (read_tables is_local F T FF)) e
  = used_reach_covered F T F1 (pull_tables r (poisoned_tables F T)) e.
Proof. reflexivity. Qed.
