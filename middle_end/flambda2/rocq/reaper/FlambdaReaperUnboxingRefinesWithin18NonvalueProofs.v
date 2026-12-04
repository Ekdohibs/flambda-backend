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

(* [plain_read_nonvalue_statement] and
   [plain_returns_unused_nonvalue_statement] of
   FlambdaReaperUnboxingRefinesWithin12Spec.v, and
   [nonvalue_unused_of_isolated_statement] and
   [plain_kinded_nonvalue_statement] of
   FlambdaReaperUnboxingRefinesWithin12KindsSpec.v, for the tables of the
   compiler's schedule. Nothing here needs review.

   The proofs are those of FlambdaReaperUnboxingRefinesWithin12Proofs.v and
   FlambdaReaperUnboxingRefinesWithin12KindsProofs.v with the lemmas for
   the tables of the schedule of
   FlambdaReaperUnboxingRefinesWithin18ValuedProofs.v,
   FlambdaReaperUnboxingRefinesWithin18ReturnsProofs.v and
   FlambdaReaperUnboxingRefinesWithin18NuReadsProofs.v; the claims proved
   by induction on the derivations of the tuples ([ret_claim_holds], and
   [nv_claim_holds] with [alias_nv]: a usage of a variable of a kind other
   than values, or an alias from it, is concluded by no rule) read no
   guard, and go through by an induction on the stages of the
   schedule. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin6Spec
  FlambdaReaperUnboxingRefinesWithin7Spec
  FlambdaReaperUnboxingRefinesWithin8Spec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin11Spec
  FlambdaReaperUnboxingRefinesWithin12Spec
  FlambdaReaperUnboxingRefinesWithin12KindsSpec FlambdaReaperScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin5Proofs
  FlambdaReaperUnboxingRefinesWithin6Proofs
  FlambdaReaperUnboxingRefinesWithin7Proofs
  FlambdaReaperUnboxingRefinesWithin9PoisonProofs
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesWithin10Proofs
  FlambdaReaperUnboxingRefinesWithin11Proofs
  FlambdaReaperUnboxingRefinesWithin12ShapeProofs
  FlambdaReaperUnboxingRefinesWithin12ReadsProofs
  FlambdaReaperWrapperShapeProofs
  FlambdaReaperFlowProofs FlambdaReaperScheduleProofs
  FlambdaReaperUnboxingRefinesClosuresScheduleProofs
  FlambdaReaperUnboxingRefinesWithin12KindsProofs
  FlambdaReaperUnboxingRefinesWithin12KindsTraversalProofs
  FlambdaReaperUnboxingRefinesWithin18CalleesProofs
  FlambdaReaperUnboxingRefinesWithin18ReadsProofs
  FlambdaReaperUnboxingRefinesWithin18ValuedProofs
  FlambdaReaperUnboxingRefinesWithin18ReturnsProofs
  FlambdaReaperUnboxingRefinesWithin18NuReadsProofs.
From OxCamlFlambda2 Require Import FlambdaReaperLeastSpec
  FlambdaReaperWrapperSpec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin10RebuiltProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module LP.
  Import FlambdaReaperLeastProofs.
  Abbreviation least_closed := least_closed (only parsing).
  Abbreviation least_derivable := least_derivable (only parsing).
  Abbreviation check_least_sound := check_least_sound (only parsing).
End LP.
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation P_any_source := P_any_source (only parsing).
  Abbreviation P_any_usage := P_any_usage (only parsing).
  Abbreviation unused_has_usage := unused_has_usage (only parsing).
End W3P.
Module W5P.
  Import FlambdaReaperUnboxingRefinesWithin5Proofs.
  Abbreviation no_local_slots := no_local_slots (only parsing).
End W5P.
Module W6P.
  Import FlambdaReaperUnboxingRefinesWithin6Proofs.
  Abbreviation aliases_of_callees := aliases_of_callees (only parsing).
  Abbreviation facts_poison_of_within := facts_poison_of_within (only parsing).
End W6P.
Module W7P.
  Import FlambdaReaperUnboxingRefinesWithin7Proofs.
  Abbreviation plain_callees_used := plain_callees_used (only parsing).
End W7P.
Module W9PP.
  Import FlambdaReaperUnboxingRefinesWithin9PoisonProofs.
  Abbreviation in_read := in_read (only parsing).
End W9PP.
Module W9P.
  Import FlambdaReaperUnboxingRefinesWithin9Proofs.
  Abbreviation plain_unit_reads_rest := plain_unit_reads_rest (only parsing).
  Abbreviation read_flow3_refines_cc := read_flow3_refines_cc (only parsing).
  Abbreviation read_flow3_observably_local :=
    read_flow3_observably_local (only parsing).
  Abbreviation read_flow3_refines_observably :=
    read_flow3_refines_observably (only parsing).
  Abbreviation read_never_refines_cc := read_never_refines_cc (only parsing).
  Abbreviation read_never_observably_local :=
    read_never_observably_local (only parsing).
  Abbreviation read_never_refines_observably :=
    read_never_refines_observably (only parsing).
End W9P.
Module W10R.
  Import FlambdaReaperUnboxingRefinesWithin10RebuiltProofs.
  Abbreviation plain_unit_facts_rebuilt :=
    plain_unit_facts_rebuilt (only parsing).
  Abbreviation args_kept_rebuilt := args_kept_rebuilt (only parsing).
End W10R.
Module W10P.
  Import FlambdaReaperUnboxingRefinesWithin10Proofs.
  Abbreviation asked_read_cases := asked_read_cases (only parsing).
  Abbreviation renamed_to_consts := renamed_to_consts (only parsing).
  Abbreviation sources_usages := sources_usages (only parsing).
  Abbreviation consts_source_unit := consts_source_unit (only parsing).
  Abbreviation fact_ok_mono_AP := fact_ok_mono_AP (only parsing).
  Abbreviation read_of_rest_dropped := read_of_rest_dropped (only parsing).
End W10P.
Module W11P.
  Import FlambdaReaperUnboxingRefinesWithin11Proofs.
  Abbreviation D_holds := D_holds (only parsing).
  Abbreviation no_escaping := no_escaping (only parsing).
  Abbreviation dead_set := dead_set (only parsing).
  Abbreviation dead_no_usages := dead_no_usages (only parsing).
  Abbreviation dead_no_sources := dead_no_sources (only parsing).
  Abbreviation dead_no_constructor := dead_no_constructor (only parsing).
  Abbreviation unread_no_usages := unread_no_usages (only parsing).
  Abbreviation iso_parts := iso_parts (only parsing).
  Abbreviation plain_returns_isolated :=
    plain_returns_isolated (only parsing).
End W11P.
Module W12Sh.
  Import FlambdaReaperUnboxingRefinesWithin12ShapeProofs.
  Abbreviation good := good (only parsing).
  Abbreviation rebuilt_good := rebuilt_good (only parsing).
  Abbreviation args_kept_callee := args_kept_callee (only parsing).
End W12Sh.
Module W12R.
  Import FlambdaReaperUnboxingRefinesWithin12ReadsProofs.
  Abbreviation plain_reads := plain_reads (only parsing).
End W12R.

Module W18.
  Import FlambdaReaperUnboxingRefinesWithin18CalleesProofs.
  Abbreviation sched_plain_callees_used :=
    sched_plain_callees_used (only parsing).
End W18.
Module W18R.
  Import FlambdaReaperUnboxingRefinesWithin18ReadsProofs.
  Abbreviation sched_plain_unit_reads_rest :=
    sched_plain_unit_reads_rest (only parsing).
End W18R.
Module W18V.
  Import FlambdaReaperUnboxingRefinesWithin18ValuedProofs.
  Abbreviation sources_usages := sources_usages (only parsing).
  Abbreviation sites_met_from := sites_met_from (only parsing).
  Abbreviation read_of_rest_dropped := read_of_rest_dropped (only parsing).
End W18V.
Module W18T.
  Import FlambdaReaperUnboxingRefinesWithin18ReturnsProofs.
  Abbreviation sched_closed := sched_closed (only parsing).
  Abbreviation sched_no_escaping_in := sched_no_escaping_in (only parsing).
  Abbreviation sched_support := sched_support (only parsing).
  Abbreviation dead_set := dead_set (only parsing).
  Abbreviation dead_no_usages := dead_no_usages (only parsing).
  Abbreviation dead_no_sources := dead_no_sources (only parsing).
  Abbreviation dead_no_constructor := dead_no_constructor (only parsing).
  Abbreviation unread_no_usages := unread_no_usages (only parsing).
  Abbreviation iso_parts := iso_parts (only parsing).
End W18T.
Module W18N.
  Import FlambdaReaperUnboxingRefinesWithin18NuReadsProofs.
  Abbreviation sched_plain_reads_nu := sched_plain_reads_nu (only parsing).
End W18N.
Module W12KP.
  Import FlambdaReaperUnboxingRefinesWithin12KindsProofs.
  Abbreviation params_of_vars := params_of_vars (only parsing).
End W12KP.
Module KTP.
  Import FlambdaReaperUnboxingRefinesWithin12KindsTraversalProofs.
  Abbreviation plain_isolated := plain_isolated (only parsing).
End KTP.

Local Abbreviation consts := Node_all_constants.

Lemma no_usages_in (T : tables) (x u : node) :
  no_usages T x = true -> (x, u) ∈ t_usages T -> False.
Proof.
  intros H Hin. unfold no_usages in H. rewrite forallb_forall in H.
  specialize (H _ Hin). cbv beta iota in H. rewrite node_eqb_refl in H.
  discriminate H.
Qed.

(* ======================================================================== *)
(* The class with the parameters of other kinds with no usages            *)
(* ======================================================================== *)

(* The node given poison in place of the constants. *)
Ltac pois_tac :=
  first
    [ assumption
    | match goal with
      | E : Node_all_constants = _ |- _ => rewrite E; assumption
      | E : _ = Node_all_constants |- _ => rewrite <- E; assumption
      end ].


Section Valued.

Variable T : tables.
Variables L1 L1' L : list fact.
Variable r : list (node * node).

Local Abbreviation F := (facts_of_list L).
Local Abbreviation FF0 := (facts_of_list L1).
Local Abbreviation FF := (rename_facts r (facts_of_list L1)).
Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation U := (unused_nodes F T).
Local Abbreviation ok := (fun id => s_has_usage S (Node_code_id id) = true).

(* Where an argument may be given poison. *)
Variable AP : node -> Prop.

Hypothesis HL : schedule_solution (fun _ => false) F T.
Hypothesis Hok : ∀ g, g ∈ L1 -> fact_ok S AP (rename_fact r g) L.
Hypothesis Hk : keys_made r.
Hypothesis Hv : vals_made r.
Hypothesis HE : facts_of_list L1' = facts_of_list L1.
Hypothesis Hg : ∀ g, g ∈ L1' -> W12Sh.good (no_usages T) L1' ok S g.
Hypothesis Hret : returns_unused_ok F T = true.
Hypothesis Hcu : check_used_code_ids T = true.
Hypothesis Hc0 : s_any_usage S consts = false.
Hypothesis Hcs : s_any_source S consts = true.
(* An argument that may be given poison has no any usage and no usages,
   or the parameters that its call reaches at its position have no
   usages. *)
Hypothesis HAP : ∀ s i w, AP s -> Fact_argument s i w ∈ L ->
  (s_any_usage S s = false ∧ ∀ u, s_usages S s u = false)
  ∨ (∀ b t, (b, i, t) ∈ f_parameter F ->
       (s_usages S b w = true ∧ s_any_usage S b = false)
       ∨ (s_sources S w b = true ∧ s_any_source P w = false) ->
       ∀ u, s_usages S t u = false).

Lemma HS : closed (fun _ => false) (graph_of_facts F) S.
Proof. exact (check_closed_sound _ _ T (proj2 HL)). Qed.

Lemma used_code_any (id : code_id) :
  s_has_usage S (Node_code_id id) = true ->
  s_any_usage S (Node_code_id id) = true.
Proof.
  intros H. unfold check_used_code_ids in Hcu. rewrite forallb_forall in Hcu.
  exact (Hcu _ (proj1 (mem_node_In _ _) H)).
Qed.

(* A node with no use aliased to the constants has their usages. *)
Lemma usages_of_alias (a u : node) :
  a ∈ U -> s_usages S a u = true -> s_alias S a consts = true ->
  s_usages S consts u = true.
Proof.
  intros Ha Hu Hal. pose proof (W3P.unused_has_usage F T a Ha) as Hn.
  assert (Ea : s_any_usage S a = false).
  { destruct (s_any_usage S a) eqn:E; [ | reflexivity ].
    rewrite (has_usage_any _ _ _ HS a E) in Hn. discriminate Hn. }
  exact (usages_alias _ _ _ HS a consts u Hu Ea Hal Hc0).
Qed.

(* A node with no use has no any usage. *)
Lemma unused_no_any (a : node) : a ∈ U -> s_any_usage S a = true -> False.
Proof.
  intros Ha E. pose proof (W3P.unused_has_usage F T a Ha) as Hn.
  rewrite (has_usage_any _ _ _ HS a E) in Hn. discriminate Hn.
Qed.

Lemma in_L1' (g : fact) : g ∈ L1 -> g ∈ L1'.
Proof.
  intros H. destruct g;
    first
      [ apply fol_alias; rewrite HE; apply fol_alias; exact H
      | apply fol_use; rewrite HE; apply fol_use; exact H
      | apply fol_accessor; rewrite HE; apply fol_accessor; exact H
      | apply fol_constructor; rewrite HE; apply fol_constructor; exact H
      | apply fol_argument; rewrite HE; apply fol_argument; exact H
      | apply fol_parameter; rewrite HE; apply fol_parameter; exact H
      | apply fol_propagate; rewrite HE; apply fol_propagate; exact H
      | apply fol_alias_if_any_source; rewrite HE;
        apply fol_alias_if_any_source; exact H
      | apply fol_any_usage; rewrite HE; apply fol_any_usage; exact H
      | apply fol_any_source; rewrite HE; apply fol_any_source; exact H
      | apply fol_any_source_if_used; rewrite HE;
        apply fol_any_source_if_used; exact H ].
Qed.

Lemma in_L1 (g : fact) : g ∈ L1' -> g ∈ L1.
Proof.
  intros H. destruct g;
    first
      [ apply fol_alias; rewrite <- HE; apply fol_alias; exact H
      | apply fol_use; rewrite <- HE; apply fol_use; exact H
      | apply fol_accessor; rewrite <- HE; apply fol_accessor; exact H
      | apply fol_constructor; rewrite <- HE; apply fol_constructor; exact H
      | apply fol_argument; rewrite <- HE; apply fol_argument; exact H
      | apply fol_parameter; rewrite <- HE; apply fol_parameter; exact H
      | apply fol_propagate; rewrite <- HE; apply fol_propagate; exact H
      | apply fol_alias_if_any_source; rewrite <- HE;
        apply fol_alias_if_any_source; exact H
      | apply fol_any_usage; rewrite <- HE; apply fol_any_usage; exact H
      | apply fol_any_source; rewrite <- HE; apply fol_any_source; exact H
      | apply fol_any_source_if_used; rewrite <- HE;
        apply fol_any_source_if_used; exact H ].
Qed.

(* A node that a use of code with a use, or any usage, makes used in the
   unit's tables. *)
Lemma use_of_code (i : code_id) (a0 : node) (a u : node) :
  a ∈ U -> renamed r a0 = a -> s_usages S a u = true ->
  s_has_usage S (Node_code_id i) = true ->
  Fact_use (Node_code_id i) a0 ∈ L1' -> s_usages S consts u = true.
Proof.
  intros Ha Ea Hu Hi Huse. apply in_L1 in Huse.
  destruct (Hok _ Huse) as [H | (g & _ & Hp)];
    cbn [rename_fact map_fact] in *;
    rewrite (renamed_code_id' r i Hk), Ea in *.
  - apply fol_use in H. exfalso. apply (unused_no_any a Ha).
    exact (any_usage_use _ _ _ HS _ a Hi H).
  - inversion Hp; subst; pois_tac.
Qed.

Lemma any_of_fact (a0 : node) (a u : node) :
  a ∈ U -> renamed r a0 = a -> s_usages S a u = true ->
  Fact_any_usage a0 ∈ L1' -> s_usages S consts u = true.
Proof.
  intros Ha Ea Hu Hany. apply in_L1 in Hany.
  destruct (Hok _ Hany) as [H | (g & _ & Hp)];
    cbn [rename_fact map_fact] in *; rewrite Ea in *.
  - apply fol_any_usage in H. exfalso. apply (unused_no_any a Ha).
    exact (any_usage_input _ _ _ HS a H).
  - inversion Hp; subst; pois_tac.
Qed.

(* A node with a use is not one with no use. *)
Lemma used_var (a0 a : node) :
  a ∈ U -> renamed r a0 = a ->
  (∃ x, a0 = Node_variable x ∧ s_has_usage S a0 = true) -> False.
Proof.
  intros Ha Ea (x & -> & Hx). rewrite (renamed_variable' r x Hk) in Ea.
  subst a. rewrite (W3P.unused_has_usage F T _ Ha) in Hx. discriminate Hx.
Qed.

Lemma usage_in (a u : node) :
  s_usages S a u = true -> (a, u) ∈ t_usages T.
Proof. intros H. apply (proj1 (mem_pair_In _ _ _)). exact H. Qed.

(* The asked nodes of [FF] have the usages of the constants. *)
Lemma asked_usages (a u : node) :
  a ∈ U -> asked_read (fun _ => false) F T FF a = true ->
  s_usages S a u = true -> s_usages S consts u = true.
Proof.
  intros Ha Hask Hu.
  destruct (W10P.asked_read_cases F T FF a Hask)
    as [Hin | [(i & Hin) | [(c & Hin) | [(rel & base & b & Hacc & Hcon & Hpr)
                                       | (b & i & w & Hpar & Harg & Hpr)]]]].
  - (* An alias to the constants. *)
    cbn [rename_facts f_alias] in Hin.
    apply in_map_iff in Hin as ([a0 f0] & Heq & Hin0).
    injection Heq as Ea Ef. apply (W10P.renamed_to_consts r f0 Hv) in Ef.
    subst f0.
    apply fol_alias in Hin0.
    destruct (Hok _ Hin0) as [H | (g & _ & Hp)];
      cbn [rename_fact map_fact] in *;
      rewrite (renamed_consts r Hk), Ea in *.
    + apply fol_alias in H.
      exact (usages_of_alias a u Ha Hu (alias_input _ _ _ HS a consts H)).
    + pose proof (Hg _ (in_L1' _ Hin0) eq_refl) as Hpg.
      destruct Hpg as [Hx | [Hany | [(i & Hi & Huse) | [(b0 & k & Hc)
                     | (x & Ex & Hnu)]]]].
      5: { (* A parameter that has no usages. *)
           exfalso. subst a0. rewrite (renamed_variable' r x Hk) in Ea.
           subst a. exact (no_usages_in T _ u Hnu (usage_in _ u Hu)). }
      * exfalso. exact (used_var a0 a Ha Ea Hx).
      * exact (any_of_fact a0 a u Ha Ea Hu Hany).
      * exact (use_of_code i a0 a u Ha Ea Hu Hi Huse).
      * apply in_L1 in Hc.
        destruct (Hok _ Hc) as [H' | (g' & _ & Hp')];
          cbn [rename_fact map_fact] in *; rewrite Ea in *.
        -- apply fol_constructor in H'. exfalso.
           unfold returns_unused_ok in Hret. rewrite forallb_forall in Hret.
           specialize (Hret _ H'). cbv beta iota in Hret.
           rewrite (W3P.unused_has_usage F T _ Ha) in Hret.
           cbn [orb] in Hret. rewrite forallb_forall in Hret.
           specialize (Hret _ (usage_in a u Hu)). cbv beta iota in Hret.
           rewrite node_eqb_refl in Hret. discriminate Hret.
        -- inversion Hp'; subst; pois_tac.
  - (* A propagate to the constants. *)
    cbn [rename_facts f_propagate] in Hin.
    apply in_map_iff in Hin as ([[i0 a0] f0] & Heq & Hin0).
    injection Heq as Ei Ea Ef. apply (W10P.renamed_to_consts r f0 Hv) in Ef.
    subst f0. apply fol_propagate in Hin0.
    destruct (Hg _ (in_L1' _ Hin0)) as (id & -> & Hid).
    rewrite (renamed_code_id' r id Hk) in Ei. subst i.
    destruct (Hok _ Hin0) as [H | (g & _ & Hp)];
      cbn [rename_fact map_fact] in *;
      rewrite (renamed_code_id' r id Hk), (renamed_consts r Hk), Ea in *.
    + apply fol_propagate in H.
      exact (usages_of_alias a u Ha Hu
               (alias_propagate _ _ _ HS _ a consts (used_code_any id Hid) H)).
    + inversion Hp.
  - (* An alias on any source to the constants. *)
    cbn [rename_facts f_alias_if_any_source] in Hin.
    apply in_map_iff in Hin as ([[c0 a0] f0] & Heq & Hin0).
    injection Heq as Ec Ea Ef. apply (W10P.renamed_to_consts r f0 Hv) in Ef.
    subst f0. apply fol_alias_if_any_source in Hin0.
    destruct (Hg _ (in_L1' _ Hin0)) as [E | (m & Em)]; [ | discriminate Em ].
    subst c0.
    destruct (Hok _ Hin0) as [H | (g & _ & Hp)];
      cbn [rename_fact map_fact] in *;
      rewrite (renamed_consts r Hk), Ea in *.
    + apply fol_alias_if_any_source in H.
      exact (usages_of_alias a u Ha Hu
               (alias_if_any_source _ _ _ HS consts a consts Hcs H)).
    + inversion Hp.
  - (* The reader of a field given a constant. *)
    cbn [rename_facts f_accessor] in Hacc.
    apply in_map_iff in Hacc as ([[a0 rel0] base0] & Heq & Hacc0).
    injection Heq as Ea Er Eb. subst rel0. apply fol_accessor in Hacc0.
    assert (HaccF : (a, rel, base) ∈ f_accessor F).
    { destruct (Hok _ Hacc0) as [H | (g & _ & Hp)];
        cbn [rename_fact map_fact] in *; rewrite Ea, Eb in *;
        [ apply fol_accessor; exact H | inversion Hp ]. }
    cbn [rename_facts f_constructor] in Hcon.
    apply in_map_iff in Hcon as ([[b0 rel0] f0] & Heq & Hcon0).
    injection Heq as Eb0 Er Ef. subst rel0.
    apply (W10P.renamed_to_consts r f0 Hv) in Ef. subst f0.
    apply fol_constructor in Hcon0.
    assert (Halias : ∀ s, (b, rel, s) ∈ f_constructor F ->
                     s_alias S a s = true).
    { intros s Hs.
      destruct Hpr as [(Hub & Hab) | (Hsb & Hab)].
      - exact (alias_constructor_usage _ _ _ HS b base rel a s Hs Hub Hab
                 HaccF).
      - apply (alias_accessor_source _ _ _ HS base b rel a s HaccF Hsb);
          [ | exact Hs ].
        destruct (s_any_source S base) eqn:E; [ | reflexivity ].
        rewrite (proj2 (W3P.P_any_source F T base) (or_introl E)) in Hab.
        discriminate Hab. }
    destruct (Hok _ Hcon0) as [H | (g & _ & Hp)];
      cbn [rename_fact map_fact] in *;
      rewrite (renamed_consts r Hk), Eb0 in *.
    + apply fol_constructor in H.
      exact (usages_of_alias a u Ha Hu (Halias consts H)).
    + inversion Hp as [ | | b' fl s Hs Hsrc Hreal | | ].
      destruct (Hg _ (in_L1' _ Hacc0) Hreal)
        as [Hx | [(i & Hi & Huse) | (keep & i & Hm & Hi & Hk0 & Hu0 & j & kk
                                     & Erel)]].
      * exfalso. exact (used_var a0 a Ha Ea Hx).
      * exact (use_of_code i a0 a u Ha Ea Hu Hi Huse).
      * (* A parameter of tupled code: its tuple is kept alive, and the
           block gives the [Is_int] read any usage of the constants. *)
        exfalso.
        assert (Hcany : s_any_usage S consts = true).
        { set (keep' := renamed r keep).
          assert (Hkacc : (keep', Field_is_int, base) ∈ f_accessor F).
          { apply in_L1 in Hk0.
            destruct (Hok _ Hk0) as [Hq | (gq & _ & Hp')];
              cbn [rename_fact map_fact] in *; rewrite Eb in *;
              [ apply fol_accessor; exact Hq | inversion Hp' ]. }
          assert (Hkm : keep' <> consts).
          { intros E. destruct Hm as (m & ->). unfold keep', renamed in E.
            destruct (find _ r) as [[x y] | ] eqn:Ef; [ | discriminate E ].
            apply find_some in Ef as [Hinr _].
            destruct (Hv _ Hinr) as (k & Ek). cbn [snd] in Ek.
            rewrite Ek in E. discriminate E. }
          assert (Hkany : s_any_usage S keep' = true).
          { apply in_L1 in Hu0.
            destruct (Hok _ Hu0) as [Hq | (gq & _ & Hp')];
              cbn [rename_fact map_fact] in *;
              rewrite (renamed_code_id' r i Hk) in *.
            - apply fol_use in Hq. exact (any_usage_use _ _ _ HS _ keep' Hi Hq).
            - inversion Hp'. exfalso. unfold keep' in Hkm. congruence. }
          assert (Hkal : ∀ s', (b, Field_is_int, s') ∈ f_constructor F ->
                         s_alias S keep' s' = true).
          { intros s' Hs'.
            destruct Hpr as [(Hub & Hab) | (Hsb & Hab)].
            - exact (alias_constructor_usage _ _ _ HS b base Field_is_int
                       keep' s' Hs' Hub Hab Hkacc).
            - apply (alias_accessor_source _ _ _ HS base b Field_is_int keep'
                       s' Hkacc Hsb); [ | exact Hs' ].
              destruct (s_any_source S base) eqn:E; [ | reflexivity ].
              rewrite (proj2 (W3P.P_any_source F T base) (or_introl E)) in Hab.
              discriminate Hab. }
          assert (Hfu : ∀ s', (b, Field_is_int, s') ∈ f_constructor F ->
                        s_field_used S b Field_is_int = true).
          { intros s' Hs'.
            assert (Hku : s_has_usage S keep' = true)
              by exact (has_usage_any _ _ _ HS _ Hkany).
            destruct (s_any_usage S b) eqn:Eab;
              [ exact (field_used_any_usage _ _ _ HS b Field_is_int s' Hs' Eab
                         eq_refl) | ].
            destruct Hpr as [(Hub & _) | (Hsb & _)];
              [ exact (field_used_usage _ _ _ HS b Field_is_int s' base keep'
                         Hs' Hub Hkacc Hku) | ].
            destruct (W18V.sources_usages F T HL base b Hsb) as [IA IU].
            destruct (s_any_usage S base) eqn:Eba;
              [ rewrite (IA eq_refl) in Eab; discriminate Eab | ].
            destruct (IU base (usages_accessor _ _ _ HS keep' Field_is_int base
                                 Hkacc Eba))
              as [E | Hub]; [ rewrite E in Eab; discriminate Eab | ].
            exact (field_used_usage _ _ _ HS b Field_is_int s' base keep' Hs'
                     Hub Hkacc Hku). }
          assert (HcI : Fact_constructor b0 Field_is_int consts ∈ L1).
          { apply in_L1. rewrite Erel in Hcon0.
            exact (Hg _ (in_L1' _ Hcon0)). }
          destruct (Hok _ HcI) as [Hq | (gq & Hgl & Hp')];
            cbn [rename_fact map_fact] in *;
            rewrite (renamed_consts r Hk), Eb0 in *.
          - apply fol_constructor in Hq.
            exact (any_usage_alias _ _ _ HS keep' consts Hkany (Hkal _ Hq)).
          - inversion Hp' as [ | | b'' fl' s' Hs' Hsrc' Hreal' | | ].
            subst gq. apply fol_constructor in Hgl.
            pose proof (any_usage_alias _ _ _ HS keep' s' Hkany (Hkal _ Hgl))
              as Has.
            exfalso. destruct Hs' as [Hs' | Hs'].
            + rewrite (has_usage_any _ _ _ HS s' Has) in Hs'. discriminate Hs'.
            + rewrite (Hfu _ Hgl) in Hs'. discriminate Hs'. }
        rewrite Hc0 in Hcany. discriminate Hcany.
  - (* A parameter given a constant. *)
    cbn [rename_facts f_parameter] in Hpar.
    apply in_map_iff in Hpar as ([[b0 i0] a0] & Heq & Hpar0).
    injection Heq as Eb Ei Ea. subst i0. apply fol_parameter in Hpar0.
    assert (HparF : (b, i, a) ∈ f_parameter F).
    { destruct (Hok _ Hpar0) as [H | (g & _ & Hp)];
        cbn [rename_fact map_fact] in *; rewrite Eb, Ea in *;
        [ apply fol_parameter; exact H | inversion Hp ]. }
    cbn [rename_facts f_argument] in Harg.
    apply in_map_iff in Harg as ([[f0 i0] w0] & Heq & Harg0).
    injection Heq as Ef Ei Ew. subst i0.
    apply (W10P.renamed_to_consts r f0 Hv) in Ef. subst f0.
    apply fol_argument in Harg0.
    assert (Hpal : ∀ s, (s, i, w) ∈ f_argument F -> s_alias S a s = true).
    { intros s Hs. destruct Hpr as [(Hub & Hab) | (Hsw & Hab)].
      - exact (alias_parameter_usage _ _ _ HS b w i a s HparF Hub Hab Hs).
      - apply (alias_argument_source _ _ _ HS w b i a s Hs Hsw);
          [ | exact HparF ].
        destruct (s_any_source S w) eqn:E; [ | reflexivity ].
        rewrite (proj2 (W3P.P_any_source F T w) (or_introl E)) in Hab.
        discriminate Hab. }
    destruct (Hok _ Harg0) as [H | (g & Hgl & Hp)];
      cbn [rename_fact map_fact] in *;
      rewrite (renamed_consts r Hk), Ew in *.
    + apply fol_argument in H.
      destruct Hpr as [(Hub & Hab) | (Hsw & Hab)].
      * exact (usages_of_alias a u Ha Hu
                 (alias_parameter_usage _ _ _ HS b w i a consts HparF Hub Hab
                    H)).
      * apply (usages_of_alias a u Ha Hu).
        apply (alias_argument_source _ _ _ HS w b i a consts H Hsw);
          [ | exact HparF ].
        destruct (s_any_source S w) eqn:E; [ | reflexivity ].
        rewrite (proj2 (W3P.P_any_source F T w) (or_introl E)) in Hab.
        discriminate Hab.
    + inversion Hp as [ | | | s i'' w' HA | ]. subst g.
      destruct (HAP s i w HA Hgl) as [[Hsa Hsu] | Hpu].
      2: { exfalso. rewrite (Hpu b a HparF Hpr u) in Hu. discriminate Hu. }
      exfalso. apply fol_argument in Hgl.
      assert (Ea0 : s_any_usage S a = false).
      { destruct (s_any_usage S a) eqn:E; [ | reflexivity ].
        exfalso. exact (unused_no_any a Ha E). }
      pose proof (usages_alias _ _ _ HS a s u Hu Ea0 (Hpal s Hgl) Hsa) as Hsu'.
      rewrite (Hsu u) in Hsu'. discriminate Hsu'.
Qed.

End Valued.

(* [plain_read_nonvalue_statement] for the tables of the schedule. *)
Theorem sched_plain_read_nonvalue_gen (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  unit_calls_ok (args_kept (traverse_unit flag u e) (solution_of_tables T))
    (first_rebuild flag u e T cannot_change pdc)
  = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  nonvalue_unused_ok T e = true ->
  returns_unused_ok (traverse_unit flag u e) T = true ->
  ∃ r : list (node * node),
    renaming_ok r e = true
    ∧ analysis_within_read (fun _ => false) r
        (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
        (traverse_unit flag u e) T
      = true.
Proof.
  intros Hpu Hcc Hpr Hco HL Hvu Hret.
  pose proof (W18R.sched_plain_unit_reads_rest flag u e T pdc Hpu Hpr HL)
    as Hreads.
  pose proof (W18.sched_plain_callees_used flag u e T cannot_change pdc Hpu
                Hcc Hpr HL) as Hcal.
  pose proof (W10P.consts_source_unit flag u e Hpu) as Hcs0.
  pose proof (FlambdaReaperUnboxingRefinesClosuresScheduleProofs
                .schedule_used_code_ids flag (fun _ => false) u e T
                W5P.no_local_slots HL) as Hcu.
  assert (E1 : first_rebuild flag u e T cannot_change pdc
               = rebuild_unit (traverse_unit flag u e) (solution_of_tables T)
                   pdc e).
  { unfold first_rebuild, rebuild_unit_cc_from_tables.
    apply FlambdaReaperCallingConventionsProofs.rebuild_unit_cc_unchanged.
    exact Hcc. }
  destruct (W12Sh.rebuilt_good (no_usages T) flag u e (traverse_unit flag u e)
              (solution_of_tables T) pdc
              (args_kept (traverse_unit flag u e) (solution_of_tables T))
              (W12Sh.args_kept_callee _ _) Hpu Hvu Hpr)
    as (L1' & HF1' & Hgood).
  { rewrite <- E1. exact Hco. }
  destruct (W10R.plain_unit_facts_rebuilt flag (fun _ => false) u e T
              cannot_change pdc (fun _ => False)
              (args_kept (traverse_unit flag u e) (solution_of_tables T))
              (fun _ => true)
              (fun en ap _ Hck H =>
                 eq_ind_r
                   (fun l => Forall2 (arg_le (fun _ => False)) l (ap_args ap))
                   (forall2_arg_le_refl (fun _ => False) (ap_args ap))
                   (rebuild_arguments_kept _ _ en ap
                      (W10R.args_kept_rebuilt _ _ _ _ _ _ en ap Hck H)))
              Hco (unit_calls_ok_true e) Hpu Hcc Hpr (proj2 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hv & Hok).
  assert (HE : facts_of_list L1' = facts_of_list L1).
  { rewrite <- HF1', <- HF1, E1. reflexivity. }
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  pose proof (W6P.aliases_of_callees r _ (traverse_unit flag u e) T Hk Hcal)
    as Hal.
  assert (Hok' : ∀ g, g ∈ L1 ->
                 fact_ok (solution_of_tables T)
                   (fun n => s_has_usage (solution_of_tables T) n = false)
                   (rename_fact r g) L)
    by (intros g Hg; exact (W10P.fact_ok_mono_AP _ _ _ _ _
                              (fun n (H : False) => False_ind _ H) (Hok g Hg))).
  rewrite HF1 in Hal |- *. rewrite HF in HL, Hreads, Hal, Hret, Hcs0 |- *.
  pose proof (check_closed_sound _ _ T (proj2 HL)) as HS.
  assert (Hfp : facts_poison_ok (fun _ => false) (facts_of_list L) T
                  (rename_facts r (facts_of_list L1)) = true).
  { apply W6P.facts_poison_of_within.
    - exact (facts_within_eq (fun _ => false) T _ L1 L r _ eq_refl HS Hok).
    - exact (W18V.sites_met_from T L1 L r HL Hok). }
  unfold analysis_within_read. rewrite Hfp, andb_true_r.
  rewrite (W18V.read_of_rest_dropped T L1 L r HL Hok' Hreads Hfp Hal).
  unfold read_usages_ok. apply orb_true_iff.
  destruct (s_any_usage (solution_of_tables
                           (poisoned_tables (facts_of_list L) T)) consts)
    eqn:Ec; [ left; reflexivity | right ].
  rewrite (W3P.P_any_usage _ T consts) in Ec.
  assert (Hcs : s_any_source (solution_of_tables T) consts = true)
    by exact (any_source_input _ _ _ HS consts Hcs0).
  apply forallb_forall. intros [a u0] Hin. cbv beta iota.
  destruct (mem_node a (read_unused (fun _ => false) (facts_of_list L) T
                          (rename_facts r (facts_of_list L1)))) eqn:Ea;
    [ | reflexivity ].
  cbn [negb orb]. apply mem_node_In in Ea.
  apply (proj1 (W9PP.in_read _ _ _ _ a)) in Ea as [HaU Hask].
  exact (asked_usages T L1 L1' L r (fun _ => False) HL Hok Hk Hv HE Hgood Hret
           Hcu Ec Hcs (fun s i w (H : False) => False_ind _ H) a u0
           HaU Hask (proj2 (mem_pair_In _ _ _) Hin)).
Qed.

(* ======================================================================== *)
(* The returns of the witnesses with no use                                 *)
(* ======================================================================== *)

Ltac unfold_rels :=
  cbn [graph_of_facts solution_of_tables holds g_alias g_use g_accessor
       g_constructor g_argument g_parameter g_propagate
       g_alias_if_any_source g_any_usage g_any_source g_any_source_if_used
       g_zero_alloc_source s_alias s_any_usage s_any_source s_has_usage
       s_has_source s_usages s_sources s_reading_field s_escaping_field
       s_field_used] in *.


(* ======================================================================== *)
(* The returns of the witnesses with no use, in the tables of the schedule  *)
(* ======================================================================== *)

Section Returns.

Variable F : facts.
Variable T : tables.
Hypothesis Hsched : schedule_solution (fun _ => false) F T.

Local Abbreviation Sol := (solution_of_tables T).

Variable Dn : node -> Prop.
Hypothesis HDn : W18T.dead_set F T Dn.
Hypothesis Hiso : returns_isolated F = true.
Hypothesis Hrr :
  ∀ to_ f w, (to_, f, w) ∈ f_accessor F -> is_return_field f = true ->
    s_has_usage Sol to_ = true ∨ is_return_node F to_ = true
    ∨ unread F to_ = true ∨ Dn w ∨ no_usages T to_ = true.

(* A usage of a node that [no_usages] accepts. *)
Lemma no_usages_derived (x u : node) :
  no_usages T x = true -> holds Sol (Atom_usages x u) = true -> False.
Proof.
  intros Hn Hh. cbn [holds solution_of_tables s_usages] in Hh.
  apply (no_usages_in T x u Hn). apply (proj1 (mem_pair_In _ _ _)).
  exact Hh.
Qed.

Definition ret_claim (a : atom) : Prop :=
  match a with
  | Atom_usages n _ =>
    is_return_node F n = true -> s_has_usage Sol n = false -> False
  | _ => True
  end.

Lemma ret_claim_holds (a : atom) : holds Sol a = true -> ret_claim a.
Proof.
  destruct (W18T.iso_parts F Hiso) as (Ia & Ig1 & Ig2 & Ial & Ip & Ii & Ic).
  intros Ha.
  apply (FlambdaReaperScheduleProofs.stage_ind (fun _ => false) F T
           ret_claim); [ | exact (proj1 Hsched) | exact Ha ].
  intros f s U a0 HU Hincl IH Hcn.
  destruct Hcn; cbn [ret_claim] in *; try exact I; intros Hr Hn.
  - (* usages_accessor *)
    unfold_rels. rewrite (Ia _ _ _ H0) in Hr. discriminate Hr.
  - (* usages_argument *)
    unfold_rels. rewrite (Ig2 _ _ _ H0) in Hr. discriminate Hr.
  - (* usages_alias *)
    pose proof (IH (Atom_usages to_ usage) H0) as IH0. cbn [ret_claim] in IH0.
    pose proof (Hincl (Atom_usages to_ usage) H0) as Hut.
    pose proof (Hincl (Atom_alias to_ from) H2) as Hal. cbn [holds] in Hal.
    assert (Hnt : s_has_usage Sol to_ = false).
    { destruct (s_has_usage Sol to_) eqn:Et; [ | reflexivity ].
      pose proof (has_usage_alias _ _ _ (W18T.sched_closed F T Hsched) _ _
                    Et Hal) as Hf.
      cbn in Hf. cbn in Hn. congruence. }
    destruct (FlambdaReaperScheduleProofs.reached_support _ F U HU
                (Atom_alias to_ from) H2) as (f1 & s1 & V & _ & HVU & Hc1).
    assert (HVT : ∀ b : atom,
               holds (solution_of_tables V) b = true -> holds Sol b = true)
      by (intros b Hb; exact (Hincl b (HVU b Hb))).
    clear H H0 H1 H2 H3.
    inversion Hc1; subst;
      try (exfalso; eapply (W18T.sched_no_escaping_in F T Hsched V HVT);
           eassumption);
      unfold_rels.
    + match goal with
      | H : (_, _) ∈ f_alias F |- _ => rewrite (Ial _ _ H) in Hr
      end.
      discriminate Hr.
    + match goal with
      | H : (_, _, _) ∈ f_propagate F |- _ => rewrite (Ip _ _ _ H) in Hr
      end.
      discriminate Hr.
    + match goal with
      | H : (_, _, _) ∈ f_alias_if_any_source F |- _ =>
        rewrite (Ii _ _ _ H) in Hr
      end.
      discriminate Hr.
    + (* alias_constructor_usage *)
      match goal with
      | Hc0 : (?b, ?rel, _) ∈ f_constructor F,
        Hu0 : mem_pair ?b ?bu (t_usages V) = true,
        Ha0 : (_, ?rel, ?bu) ∈ f_accessor F |- _ =>
        pose proof (HVT (Atom_usages b bu) Hu0) as Hbu;
        destruct (is_return_field rel) eqn:Ef;
        [ destruct (Hrr _ _ _ Ha0 Ef) as [E | [E | [E | [E | E]]]]
        | rewrite (Ic _ _ _ Hc0 Ef) in Hr; discriminate Hr ];
        [ cbn in E; congruence
        | exact (IH0 E Hnt)
        | exact (W18T.unread_no_usages F T Hsched _ _ E Hut)
        | pose proof (W18T.dead_no_usages F T Hsched Dn HDn _ _ E Hbu) as Eb;
          rewrite <- Eb in E;
          exact (W18T.dead_no_constructor F T Dn HDn _ _ _ E Hc0)
        | exact (no_usages_derived _ _ E Hut) ]
      end.
    + discriminate.
    + match goal with
      | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig1 _ _ _ H) in Hr
      end.
      discriminate Hr.
    + (* alias_accessor_source *)
      match goal with
      | Hc0 : (?bs, ?rel, _) ∈ f_constructor F,
        Hs0 : mem_pair ?b ?bs (t_sources V) = true,
        Ha0 : (_, ?rel, ?b) ∈ f_accessor F |- _ =>
        pose proof (HVT (Atom_sources b bs) Hs0) as Hbs;
        destruct (is_return_field rel) eqn:Ef;
        [ destruct (Hrr _ _ _ Ha0 Ef) as [E | [E | [E | [E | E]]]]
        | rewrite (Ic _ _ _ Hc0 Ef) in Hr; discriminate Hr ];
        [ cbn in E; congruence
        | exact (IH0 E Hnt)
        | exact (W18T.unread_no_usages F T Hsched _ _ E Hut)
        | exact (W18T.dead_no_sources F T Hsched Dn HDn _ _ E Hbs)
        | exact (no_usages_derived _ _ E Hut) ]
      end.
    + discriminate.
    + match goal with
      | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig1 _ _ _ H) in Hr
      end.
      discriminate Hr.
Qed.

End Returns.

(* [returns_unused_of_set_nv] of
   FlambdaReaperUnboxingRefinesWithin12Proofs.v for the tables of the
   schedule. *)
Lemma sched_returns_unused_of_set_nv (F : facts) (T : tables)
    (Dn : node -> Prop) :
  schedule_solution (fun _ => false) F T ->
  returns_isolated F = true ->
  W18T.dead_set F T Dn ->
  (∀ to_ f w, (to_, f, w) ∈ f_accessor F -> is_return_field f = true ->
     s_has_usage (solution_of_tables T) to_ = true
     ∨ is_return_node F to_ = true ∨ unread F to_ = true ∨ Dn w
     ∨ no_usages T to_ = true) ->
  returns_unused_ok F T = true.
Proof.
  intros Hsched Hiso HDn Hrr. unfold returns_unused_ok.
  apply forallb_forall. intros [[b relation] n] Hin. cbv beta iota.
  destruct relation; try reflexivity.
  destruct (s_has_usage (solution_of_tables T) n) eqn:En; [ reflexivity | ].
  cbn [orb]. apply forallb_forall. intros [x y] Hxy. cbv beta iota.
  destruct (node_eqb x n) eqn:Ex; [ | reflexivity ]. exfalso.
  apply node_eqb_eq in Ex. subst x.
  assert (Hu : holds (solution_of_tables T) (Atom_usages n y) = true).
  { change (mem_pair n y (t_usages T) = true). apply mem_pair_In.
    exact Hxy. }
  apply (ret_claim_holds F T Hsched Dn HDn Hiso Hrr _ Hu); [ | exact En ].
  unfold is_return_node. apply existsb_exists.
  exists (b, Field_return_of_call r, n). split; [ exact Hin | ].
  cbn. apply node_eqb_refl.
Qed.

(* [plain_returns_unused_nonvalue_statement] for the tables of the
   schedule. *)
Theorem sched_plain_returns_unused_nonvalue_gen
    (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (pdc : bool) :
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  nonvalue_unused_ok T e = true ->
  returns_unused_ok (traverse_unit flag u e) T = true.
Proof.
  intros Hpu Hpr HL Hvu.
  destruct (W18N.sched_plain_reads_nu (no_usages T) flag u e T pdc Hpu Hpr
              HL Hvu)
    as (Dn & HDn & Hrr).
  exact (sched_returns_unused_of_set_nv _ T Dn HL
           (W11P.plain_returns_isolated flag u e Hpu) HDn Hrr).
Qed.


(* ======================================================================== *)
(* The variables of other kinds than values have no usages                  *)
(* ======================================================================== *)

Lemma forallb_at {A : Type} (p : A -> bool) (l : list A) (x : A) :
  forallb p l = true -> x ∈ l -> p x = true.
Proof. intros H Hx. rewrite forallb_forall in H. exact (H x Hx). Qed.

Ltac split_tests H :=
  repeat match type of H with
  | (_ && _) = true =>
    let H' := fresh H in apply andb_true_iff in H as [H H']
  end.

Section Isolated.

Variable F : facts.
Variable T : tables.
Hypothesis Hleast : schedule_solution (fun _ => false) F T.
Variable NV : list variable.
Hypothesis Hiso : nonvalue_isolated NV F = true.

Local Abbreviation Sol := (solution_of_tables T).

Lemma iso_nv :
  (∀ t f b, (t, f, b) ∈ f_accessor F -> nv_node NV b = false)
  ∧ (∀ fr i b, (fr, i, b) ∈ f_argument F -> nv_node NV fr = false)
  ∧ (∀ fr i b, (fr, i, b) ∈ f_argument F -> nv_node NV b = false)
  ∧ (∀ t fr, (t, fr) ∈ f_alias F -> nv_node NV fr = true ->
       nv_node NV t = true)
  ∧ (∀ c t fr, (c, t, fr) ∈ f_propagate F -> nv_node NV fr = true ->
       nv_node NV t = true)
  ∧ (∀ c t fr, (c, t, fr) ∈ f_alias_if_any_source F ->
       nv_node NV fr = false)
  ∧ (∀ b f fr, (b, f, fr) ∈ f_constructor F -> nv_node NV fr = false).
Proof.
  pose proof Hiso as H. unfold nonvalue_isolated in H. split_tests H.
  repeat split.
  - intros t f b Hin. pose proof (forallb_at _ _ _ H Hin) as E. cbn in E.
    apply negb_true_iff in E. exact E.
  - intros fr i b Hin. pose proof (forallb_at _ _ _ H4 Hin) as E. cbn in E.
    apply negb_true_iff, orb_false_iff in E. exact (proj1 E).
  - intros fr i b Hin. pose proof (forallb_at _ _ _ H4 Hin) as E. cbn in E.
    apply negb_true_iff, orb_false_iff in E. exact (proj2 E).
  - intros t fr Hin Hn. pose proof (forallb_at _ _ _ H3 Hin) as E.
    cbn beta iota in E. rewrite Hn in E. exact E.
  - intros c t fr Hin Hn. pose proof (forallb_at _ _ _ H2 Hin) as E.
    cbn beta iota in E. rewrite Hn in E. exact E.
  - intros c t fr Hin. pose proof (forallb_at _ _ _ H1 Hin) as E. cbn in E.
    apply negb_true_iff in E. exact E.
  - intros b f fr Hin. pose proof (forallb_at _ _ _ H0 Hin) as E. cbn in E.
    apply negb_true_iff in E. exact E.
Qed.

(* An alias from a variable of [NV] is into a variable of [NV]. *)
Lemma alias_nv (t fr : node) :
  holds Sol (Atom_alias t fr) = true -> nv_node NV fr = true ->
  nv_node NV t = true.
Proof.
  destruct iso_nv as (Ia & Ig1 & Ig2 & Ial & Ip & Ii & Ic).
  intros Hd Hn.
  destruct (W18T.sched_support F T Hleast _ Hd) as (f0 & s0 & V & HVT & Hc).
  inversion Hc; subst;
    try (exfalso; eapply (W18T.sched_no_escaping_in F T Hleast V HVT);
         eassumption);
    unfold_rels.
  - eapply Ial; eassumption.
  - eapply Ip; eassumption.
  - match goal with
    | H : (_, _, _) ∈ f_alias_if_any_source F |- _ =>
      rewrite (Ii _ _ _ H) in Hn
    end.
    discriminate Hn.
  - match goal with
    | H : (_, _, _) ∈ f_constructor F |- _ => rewrite (Ic _ _ _ H) in Hn
    end.
    discriminate Hn.
  - discriminate.
  - match goal with
    | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig1 _ _ _ H) in Hn
    end.
    discriminate Hn.
  - match goal with
    | H : (_, _, _) ∈ f_constructor F |- _ => rewrite (Ic _ _ _ H) in Hn
    end.
    discriminate Hn.
  - discriminate.
  - match goal with
    | H : (_, _, _) ∈ f_argument F |- _ => rewrite (Ig1 _ _ _ H) in Hn
    end.
    discriminate Hn.
Qed.

Definition nv_claim (a : atom) : Prop :=
  match a with
  | Atom_usages n _ => nv_node NV n = true -> False
  | _ => True
  end.

Lemma nv_claim_holds (a : atom) : holds Sol a = true -> nv_claim a.
Proof.
  destruct iso_nv as (Ia & Ig1 & Ig2 & Ial & Ip & Ii & Ic).
  intros Ha.
  apply (FlambdaReaperScheduleProofs.stage_ind (fun _ => false) F T
           nv_claim); [ | exact (proj1 Hleast) | exact Ha ].
  intros f s U a0 HU Hincl IH Hcn.
  destruct Hcn; cbn [nv_claim] in *; try exact I; intros Hn.
  - unfold_rels. rewrite (Ia _ _ _ H0) in Hn. discriminate Hn.
  - unfold_rels. rewrite (Ig2 _ _ _ H0) in Hn. discriminate Hn.
  - exact (IH (Atom_usages to_ usage) H0
             (alias_nv _ _ (Hincl (Atom_alias to_ from) H2) Hn)).
Qed.

Lemma no_usages_nv (x : variable) :
  among x NV = true -> no_usages T (Node_variable x) = true.
Proof.
  intros Hx. unfold no_usages. apply forallb_forall. intros [y u] Hin.
  cbv beta iota. destruct (node_eqb y (Node_variable x)) eqn:E;
    [ | reflexivity ].
  exfalso. apply node_eqb_eq in E. subst y.
  assert (Hu : holds Sol (Atom_usages (Node_variable x) u) = true).
  { change (mem_pair (Node_variable x) u (t_usages T) = true).
    apply mem_pair_In. exact Hin. }
  exact (nv_claim_holds _ Hu Hx).
Qed.

End Isolated.


(* [nonvalue_unused_of_isolated_statement] for the tables of the
   schedule. *)
Theorem sched_nonvalue_unused_of_isolated_gen (F : facts) (T : tables)
    (e : expr) :
  schedule_solution (fun _ => false) F T ->
  nonvalue_isolated (unit_nonvalue_vars e) F = true ->
  nonvalue_unused_ok T e = true.
Proof.
  intros HL Hiso. unfold nonvalue_unused_ok.
  assert (HP : ∀ x, x ∈ unit_nonvalue_vars e ->
                 no_usages T (Node_variable x) = true).
  { intros x Hx. apply (no_usages_nv F T HL _ Hiso).
    apply among_In. exact Hx. }
  destruct (W12KP.params_of_vars (fun x => no_usages T (Node_variable x)))
    as [He _].
  destruct e; try (apply He; exact HP).
  cbn [unit_params_ok]. cbn [unit_nonvalue_vars] in HP.
  apply andb_true_iff; split.
  - apply forallb_forall. intros b Hb.
    destruct b as [id c | id | s k]; try reflexivity. apply He.
    intros x Hx. apply HP. apply in_or_app. left. apply in_flat_map.
    exists (Bind_code id c). split; [ exact Hb | exact Hx ].
  - apply He. intros x Hx. apply HP. apply in_or_app. right. exact Hx.
Qed.


(* [plain_kinded_nonvalue_statement] for the tables of the schedule. *)
Theorem sched_plain_kinded_nonvalue_gen (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) :
  plain_unit e = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  kinded_unit e = true ->
  nonvalue_unused_ok T e = true.
Proof.
  intros Hpu HL Hk.
  exact (sched_nonvalue_unused_of_isolated_gen _ T e HL
           (KTP.plain_isolated flag u e Hpu Hk)).
Qed.
