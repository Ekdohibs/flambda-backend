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

(* The proofs of FlambdaReaperUnboxingRefinesWithin8Spec.v. Nothing here
   needs review.

   [unrelated_parameter]: the premises are computed. For a renaming [r]
   that [renaming_ok] allows, the check [facts_poison_ok] keeps the alias
   of [x30] to the parameter node of code 20 within the aliases of the
   tables with poison, and the parameter facts within those of the unit,
   so that [r] maps the parameter node of the first rebuilt unit to that of
   the unit ([param_node]); the node is then in [needed_unused], and the
   usages of [x30] are not those of the constants. The checks are taken
   apart by lemmas on facts and tables that are not computed
   ([poison_ok_parts], [needed_parts]): the kernel would otherwise compute
   the traversal of the example while checking the steps.

   [needed_reached]: [reached_of_needed] of
   FlambdaReaperUnboxingRefinesWithin8PoisonProofs.v; the statements of
   the new check: those of FlambdaReaperUnboxingRefinesWithin7Proofs.v with
   [reached_closed_graph] in place of [needed_closed_graph].
   [plain_analysis_within_rebuilt_first]: the proof of
   [plain_analysis_within_rebuilt_kept] there with the relation of the two
   runs that reads the condition on the arguments off the rebuilt terms
   ([plain_unit_facts_rebuilt] of
   FlambdaReaperUnboxingRefinesWithin8SimProofs.v). The examples are
   computed. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperLeast FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperWrapperSpec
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
  FlambdaReaperUnboxingRefinesOver2Spec
  FlambdaReaperUnboxingRefinesReach3Proofs
  FlambdaReaperUnboxingRefinesCallsProofs
  FlambdaReaperUnboxingRefinesUnitFlowProofs
  FlambdaReaperUnboxingRefinesWithinProofs
  FlambdaReaperUnboxingRefinesWithin2Proofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperLocalFieldsProofs FlambdaReaperCallingConventionsSpec
  FlambdaReaperCallingConventionsProofs FlambdaReaperNeverReturnsSpec
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin5Proofs
  FlambdaReaperUnboxingRefinesWithin6Proofs FlambdaReaperWrapperShapeProofs
  FlambdaReaperUnboxingRefinesWithin7CalleeProofs
  FlambdaReaperUnboxingRefinesWithin6PoisonProofs
  FlambdaReaperUnboxingRefinesWithin7SimProofs
  FlambdaReaperUnboxingRefinesWithin7PoisonProofs
  FlambdaReaperUnboxingRefinesWithin7Proofs
  FlambdaReaperUnboxingRefinesWithin8PoisonProofs
  FlambdaReaperUnboxingRefinesWithin8SimProofs.
From OxCamlFlambda2 Require Import FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin5SimProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W2P.
  Import FlambdaReaperUnboxingRefinesWithin2Proofs.
  Abbreviation renamed_variable := renamed_variable (only parsing).
End W2P.
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation inb_In := inb_In (only parsing).
  Abbreviation in_rename_argument := in_rename_argument (only parsing).
  Abbreviation renamed_all_constants := renamed_all_constants (only parsing).
  Abbreviation facts_poison_graph := facts_poison_graph (only parsing).
  Abbreviation poison_graph := poison_graph (only parsing).
  Abbreviation flow_reach2_used := flow_reach2_used (only parsing).
  Abbreviation over_reach_used := over_reach_used (only parsing).
  Abbreviation rem_reach_used := rem_reach_used (only parsing).
End W3P.
Module W7PP.
  Import FlambdaReaperUnboxingRefinesWithin7PoisonProofs.
  Abbreviation in_needed := in_needed (only parsing).
  Abbreviation asked_param := asked_param (only parsing).
  Abbreviation needed_poison_ok_spec := needed_poison_ok_spec (only parsing).
End W7PP.
Module W7P.
  Import FlambdaReaperUnboxingRefinesWithin7Proofs.
  Abbreviation plain_analysis_within_rebuilt_kept :=
    plain_analysis_within_rebuilt_kept (only parsing).
  Abbreviation rebuilt_needed := rebuilt_needed (only parsing).
  Abbreviation plain_callees_used := plain_callees_used (only parsing).
End W7P.
Module W6P.
  Import FlambdaReaperUnboxingRefinesWithin6Proofs.
  Abbreviation rebuilt_graph_renamed := rebuilt_graph_renamed (only parsing).
  Abbreviation aliases_of_callees := aliases_of_callees (only parsing).
  Abbreviation facts_poison_of_within := facts_poison_of_within (only parsing).
  Abbreviation rebuilt_of_reads := rebuilt_of_reads (only parsing).
  Abbreviation rebuilt_flow3_refines_cc :=
    rebuilt_flow3_refines_cc (only parsing).
  Abbreviation rebuilt_flow3_observably_local :=
    rebuilt_flow3_observably_local (only parsing).
  Abbreviation rebuilt_flow3_refines_observably :=
    rebuilt_flow3_refines_observably (only parsing).
  Abbreviation rebuilt_never_refines_cc :=
    rebuilt_never_refines_cc (only parsing).
  Abbreviation rebuilt_never_observably_local :=
    rebuilt_never_observably_local (only parsing).
  Abbreviation rebuilt_never_refines_observably :=
    rebuilt_never_refines_observably (only parsing).
End W6P.
Module W8PP.
  Import FlambdaReaperUnboxingRefinesWithin8PoisonProofs.
  Abbreviation reached_of_needed := reached_of_needed (only parsing).
  Abbreviation reached_poison_ok_spec := reached_poison_ok_spec (only parsing).
  Abbreviation reached_closed_graph := reached_closed_graph (only parsing).
  Abbreviation reached_local_reads_used :=
    reached_local_reads_used (only parsing).
  Abbreviation reached_reach := reached_reach (only parsing).
End W8PP.
Module W6PP.
  Import FlambdaReaperUnboxingRefinesWithin6PoisonProofs.
  Abbreviation plain_unit_poison_reads_sim :=
    plain_unit_poison_reads_sim (only parsing).
End W6PP.
Module W5P.
  Import FlambdaReaperUnboxingRefinesWithin5Proofs.
  Abbreviation no_local_slots := no_local_slots (only parsing).
End W5P.
Module W8S.
  Import FlambdaReaperUnboxingRefinesWithin8SimProofs.
  Abbreviation plain_unit_facts_rebuilt :=
    plain_unit_facts_rebuilt (only parsing).
  Abbreviation args_kept_rebuilt := args_kept_rebuilt (only parsing).
End W8S.
Module UPE.
  Import UnrelatedParamExample.
  Abbreviation facts := facts (only parsing).
  Abbreviation tables := tables (only parsing).
  Abbreviation unit_expr := unit_expr (only parsing).
  Abbreviation facts1 := facts1 (only parsing).
End UPE.

(* ======================================================================== *)
(* A parameter at the position of a constant given to other code           *)
(* ======================================================================== *)

Local Abbreviation consts := Node_all_constants.
Local Abbreviation x30 := (Node_variable 30%positive).
Local Abbreviation p20 := (Node_made 6).

(* Membership in the renamed facts, and the solution of tables, on facts
   and tables that are not computed. *)
Lemma in_rename_alias (r : list (node * node)) (F1 : facts) (a b : node) :
  (a, b) ∈ f_alias F1 ->
  (renamed r a, renamed r b) ∈ f_alias (rename_facts r F1).
Proof.
  intros H. exact (in_map (fun '(a, b) => (renamed r a, renamed r b)) _
                     (_, _) H).
Qed.

Lemma in_rename_param (r : list (node * node)) (F1 : facts) (a : node)
    (i : nat) (b : node) :
  (a, i, b) ∈ f_parameter F1 ->
  (renamed r a, i, renamed r b) ∈ f_parameter (rename_facts r F1).
Proof.
  intros H. exact (in_map (fun '(a, i, b) => (renamed r a, i, renamed r b))
                     _ (_, _, _) H).
Qed.

Lemma s_alias_tables (X : tables) (a b : node) :
  s_alias (solution_of_tables X) a b = mem_pair a b (t_alias X).
Proof. reflexivity. Qed.

(* The nodes that [x30] may be aliased to in the tables with poison, and
   the parameter nodes of the unit at position 0, read off the computed
   lists by a boolean check (no hypothesis is reduced). *)
Lemma pairs_of_x30 (l : list (node * node)) (m : node) :
  forallb (fun '(a, b) => negb (node_eqb a x30) || node_eqb b p20
                          || node_eqb b consts) l = true ->
  mem_pair x30 m l = true -> m = p20 ∨ m = consts.
Proof.
  intros Hl H. apply mem_pair_In in H. rewrite forallb_forall in Hl.
  specialize (Hl _ H). cbv beta iota in Hl.
  rewrite node_eqb_refl in Hl. cbn [negb orb] in Hl.
  apply orb_true_iff in Hl as [Hl | Hl]; apply node_eqb_eq in Hl;
    [ left | right ]; exact Hl.
Qed.

Lemma x30_alias (m : node) :
  mem_pair x30 m (f_alias UPE.facts)
  || s_alias (solution_of_tables (poisoned_tables UPE.facts UPE.tables))
       x30 m
  = true ->
  m = p20 ∨ m = consts.
Proof.
  rewrite s_alias_tables. intros H.
  apply orb_true_iff in H as [H | H]; refine (pairs_of_x30 _ _ _ H);
    vm_compute; reflexivity.
Qed.

Lemma param_at_0 (b m : node) :
  (b, 0, m) ∈ f_parameter UPE.facts -> m = Node_made 12 ∨ m = p20.
Proof.
  intros H.
  assert (Hl : forallb (fun '(_, i, n) => negb (Nat.eqb i 0)
                                          || node_eqb n (Node_made 12)
                                          || node_eqb n p20)
                 (f_parameter UPE.facts) = true)
    by (vm_compute; reflexivity).
  rewrite forallb_forall in Hl. specialize (Hl _ H). cbv beta iota in Hl.
  rewrite Nat.eqb_refl in Hl. cbn [negb orb] in Hl.
  apply orb_true_iff in Hl as [Hl | Hl]; apply node_eqb_eq in Hl;
    [ left | right ]; exact Hl.
Qed.

(* The parts of the checks that the proof reads. *)
Lemma poison_ok_parts (is_local : field -> bool) (F : facts) (T : tables)
    (F1 : facts) :
  facts_poison_ok is_local F T F1 = true ->
  forallb
    (fun '(a, b) =>
       mem_pair a b (f_alias F)
       || s_alias (solution_of_tables (poisoned_tables F T)) a b)
    (f_alias F1) = true
  ∧ list_within node_nat_node_eq_dec (f_parameter F1) (f_parameter F)
    = true.
Proof.
  unfold facts_poison_ok. intros Hf.
  repeat match type of Hf with
    | _ && _ = true => apply andb_true_iff in Hf as [Hf ?]
    end.
  split; assumption.
Qed.

Lemma needed_parts (is_local : field -> bool) (r : list (node * node))
    (F1 F : facts) (T : tables) :
  analysis_within_needed is_local r F1 F T = true ->
  needed_poison_ok F T (rename_facts r F1) is_local = true
  ∧ facts_poison_ok is_local F T (rename_facts r F1) = true.
Proof.
  unfold analysis_within_needed. intros H.
  apply andb_true_iff in H. exact H.
Qed.

(* A renaming that keeps the facts of the first rebuilt unit within those
   of the unit maps the parameter node of code 20 to that of the unit. *)
Lemma param_node (r : list (node * node)) :
  renaming_ok r UPE.unit_expr = true ->
  facts_poison_ok (fun _ => false) UPE.facts UPE.tables
    (rename_facts r UPE.facts1) = true ->
  renamed r p20 = p20.
Proof.
  intros Hr Hf. destruct (poison_ok_parts _ _ _ _ Hf) as [Hal Hpa].
  assert (Hv : renamed r x30 = x30).
  { apply (W2P.renamed_variable r UPE.unit_expr 30%positive Hr).
    apply (proj1 (among_In _ _)). vm_compute. reflexivity. }
  assert (Ha : (x30, p20) ∈ f_alias UPE.facts1)
    by (apply (proj1 (mem_pair_In _ _ _)); vm_compute; reflexivity).
  apply (in_rename_alias r) in Ha. rewrite Hv in Ha.
  rewrite forallb_forall in Hal. specialize (Hal _ Ha).
  assert (Hp : (Node_made 7, 0, p20) ∈ f_parameter UPE.facts1)
    by (apply (W3P.inb_In node_nat_node_eq_dec); vm_compute; reflexivity).
  apply (in_rename_param r) in Hp.
  pose proof (list_within_In _ _ _ Hpa _ Hp) as Hp'.
  destruct (x30_alias _ Hal) as [E | E]; [ exact E | ].
  destruct (param_at_0 _ _ Hp') as [E' | E'];
    [ rewrite E in E'; discriminate E' | exact E' ].
Qed.

Theorem unrelated_parameter : unrelated_parameter_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split.
  { intros id Hid. apply (proj1 (among_In _ _)) in Hid. vm_compute in Hid.
    destruct Hid as [<- | [<- | []]]; vm_compute; reflexivity. }
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    UPE.facts 80); vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  intros r Hr.
  destruct (analysis_within_needed (fun _ => false) r UPE.facts1 UPE.facts
              UPE.tables) eqn:E; [ exfalso | reflexivity ].
  destruct (needed_parts _ _ _ _ _ E) as [Hn Hf].
  pose proof (param_node r Hr Hf) as Hm.
  assert (Hp : (Node_made 7, 0, p20) ∈ f_parameter UPE.facts1)
    by (apply (W3P.inb_In node_nat_node_eq_dec); vm_compute; reflexivity).
  apply (in_rename_param r) in Hp. rewrite Hm in Hp.
  assert (Ha : (consts, 0, Node_made 15) ∈ f_argument UPE.facts1)
    by (apply (W3P.inb_In node_nat_node_eq_dec); vm_compute; reflexivity).
  apply (W3P.in_rename_argument r) in Ha.
  rewrite (W3P.renamed_all_constants r UPE.unit_expr Hr) in Ha.
  assert (HN : p20 ∈ needed_unused UPE.facts UPE.tables
                       (rename_facts r UPE.facts1)).
  { apply (proj2 (W7PP.in_needed _ _ _ p20)). split.
    - apply (proj1 (mem_node_In _ _)). vm_compute. reflexivity.
    - exact (W7PP.asked_param _ _ _ _ _ Hp Ha). }
  destruct (W7PP.needed_poison_ok_spec _ _ _ _ Hn) as (Hcu & _).
  assert (Hu : s_usages (solution_of_tables UPE.tables) p20 x30 = true)
    by (vm_compute; reflexivity).
  assert (Hc : s_any_usage (solution_of_tables UPE.tables) consts = false)
    by (vm_compute; reflexivity).
  pose proof (Hcu _ _ Hu HN Hc) as H. revert H. vm_compute. discriminate.
Qed.

(* ======================================================================== *)
(* Parameters asked a constant only by the calls that reach them            *)
(* ======================================================================== *)

Theorem needed_reached : needed_reached_statement.
Proof.
  intros is_local r F1 F T Hw. unfold analysis_within_needed in Hw.
  apply andb_true_iff in Hw as [Hu Hf].
  unfold analysis_within_reached. rewrite Hf, andb_true_r.
  exact (W8PP.reached_of_needed is_local F T _ Hu).
Qed.

Theorem reached_closed : reached_closed_statement.
Proof.
  intros is_local r F1 F T Hw Hc Hl.
  unfold analysis_within_reached in Hw. apply andb_true_iff in Hw as [Hu Hf].
  destruct (W8PP.reached_poison_ok_spec is_local F T _ Hu)
    as (Hcu & Hcc & Hca & Haias & Harf & Harb & Hcons & Hacc).
  pose proof (W6P.rebuilt_graph_renamed is_local r F1 F T Hf) as Hg.
  pose proof (pull_tables_pulls r (reached_tables F T (rename_facts r F1)))
    as Hp.
  pose proof (check_closed_sound is_local _ _ Hc) as HS.
  split.
  - exact (closed_renamed r is_local _ _ _ _ Hp Hg
             (W8PP.reached_closed_graph is_local F T _ HS Haias Harf Harb
                Hcons Hacc Hcu Hcc Hca)).
  - exact (local_reads_used_renamed r is_local _ _ _ _ Hp Hg
             (W8PP.reached_local_reads_used is_local F T _ Hacc
                (FlambdaReaperLocalFieldsProofs.check_local_reads_used_sound
                   is_local _ _ Hl))).
Qed.

Theorem reached_used_reach_covered : reached_used_reach_covered_statement.
Proof.
  intros is_local r F1 F T e Hok Hw.
  rewrite W8PP.reached_reach.
  unfold analysis_within_reached in Hw. apply andb_true_iff in Hw as [_ Hf].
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

Theorem reached_flow3_refines_cc :
  reached_flow3_refines_cc_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hfrag Hclosed Hlrs Hfrag1 Hok Hw Hcalls Hcheck.
  destruct (reached_closed is_local r _ _ T Hw Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (tables_flow3_refines_cc flag is_local u e T _ cannot_change
           dominated to_unbox pdc nr Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1
           Hcalls (reached_used_reach_covered is_local r _ _ T e Hok
              Hw) Hcheck).
Qed.

Theorem reached_flow3_observably_local :
  reached_flow3_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (reached_flow3_refines_cc flag is_local u e T cannot_change
              dominated to_unbox pdc nr r Hslots Hfrag Hclosed Hlrs Hfrag1
              Hok Hw Hcalls Hcheck)).
Qed.

Theorem reached_flow3_refines_observably :
  reached_flow3_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (reached_flow3_observably_local flag is_local u e T
           cannot_change
           dominated to_unbox pdc nr r Hslots Hfrag Hany Hrk Hwf Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hok Hw Hcalls Hcheck).
Qed.

Theorem reached_never_refines_cc :
  reached_never_refines_cc_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hfrag Hclosed Hlrs Hfrag1 Hok Hw Hcalls Hcheck.
  destruct (reached_closed is_local r _ _ T Hw Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (tables_never_refines_cc flag is_local u e T _ cannot_change
           dominated to_unbox pdc Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1
           Hcalls (reached_used_reach_covered is_local r _ _ T e Hok
              Hw) Hcheck).
Qed.

Theorem reached_never_observably_local :
  reached_never_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (reached_never_refines_cc flag is_local u e T cannot_change
              dominated to_unbox pdc r Hslots Hfrag Hclosed Hlrs Hfrag1
              Hok Hw Hcalls Hcheck)).
Qed.

Theorem reached_never_refines_observably :
  reached_never_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (reached_never_observably_local flag is_local u e T
           cannot_change
           dominated to_unbox pdc r Hslots Hfrag Hany Hrk Hwf Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hok Hw Hcalls Hcheck).
Qed.

Theorem plain_analysis_within_reached_kept :
  plain_analysis_within_reached_kept_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hco HL Hcu.
  destruct (W7P.plain_analysis_within_rebuilt_kept flag u e T cannot_change
              pdc Hpu Hcc Hpr Hco HL Hcu)
    as (r & Hok & Hw).
  exists r. split; [ exact Hok | ].
  apply needed_reached. apply W7P.rebuilt_needed. exact Hw.
Qed.

Theorem reached_examples : reached_examples_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; vm_compute; reflexivity.
Qed.

(* ======================================================================== *)
(* The arguments of the calls of the first rebuilt unit                     *)
(* ======================================================================== *)

Theorem plain_analysis_within_rebuilt_first :
  plain_analysis_within_rebuilt_first_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hco HL Hcu.
  pose proof (W6PP.plain_unit_poison_reads_sim flag u e T pdc Hpu Hpr HL Hcu)
    as Hreads.
  pose proof (W7P.plain_callees_used flag u e T cannot_change pdc Hpu Hcc Hpr
                HL) as Hcal.
  destruct (W8S.plain_unit_facts_rebuilt flag (fun _ => false) u e T
              cannot_change pdc False
              (args_kept (traverse_unit flag u e) (solution_of_tables T))
              (fun en ap Hck H =>
                 eq_ind_r (fun l => Forall2 (arg_le False) l (ap_args ap))
                   (forall2_arg_le_refl False (ap_args ap))
                   (rebuild_arguments_kept _ _ en ap
                      (W8S.args_kept_rebuilt _ _ _ _ _ _ en ap Hck H)))
              Hco Hpu Hcc Hpr (proj1 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hok).
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  pose proof (W6P.aliases_of_callees r _ (traverse_unit flag u e) T Hk Hcal)
    as Hal.
  rewrite HF1 in Hal |- *. rewrite HF in HL, Hreads, Hal |- *.
  assert (Hfp : facts_poison_ok (fun _ => false) (facts_of_list L) T
                  (rename_facts r (facts_of_list L1)) = true).
  { apply W6P.facts_poison_of_within.
    - exact (facts_within_eq (fun _ => false) T _ L1 L r False eq_refl
               (FlambdaReaperSolutionProofs.check_closed_sound _ _ T
                  (proj1 HL))
               Hok).
    - exact (sites_met_from T L1 L r HL Hok). }
  unfold analysis_within_rebuilt. rewrite Hfp, andb_true_r.
  exact (W6P.rebuilt_of_reads _ _ T _ Hreads Hfp Hal).
Qed.

Ltac finish_w8 :=
  first
    [ assumption
    | exact W5P.no_local_slots
    | left; intros; reflexivity
    | match goal with
      | H : least_solution _ _ _ |- check_closed _ _ _ = true =>
        exact (proj1 H)
      end ].

Theorem plain_rebuilt_first_flow3_refines_cc :
  plain_rebuilt_first_flow3_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_rebuilt_first flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W6P.rebuilt_flow3_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w8.
Qed.

Theorem plain_rebuilt_first_flow3_observably_local :
  plain_rebuilt_first_flow3_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_rebuilt_first flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W6P.rebuilt_flow3_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w8.
Qed.

Theorem plain_rebuilt_first_flow3_refines_observably :
  plain_rebuilt_first_flow3_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_rebuilt_first flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W6P.rebuilt_flow3_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w8.
Qed.

Theorem plain_rebuilt_first_never_refines_cc :
  plain_rebuilt_first_never_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_rebuilt_first flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W6P.rebuilt_never_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w8.
Qed.

Theorem plain_rebuilt_first_never_observably_local :
  plain_rebuilt_first_never_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_rebuilt_first flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W6P.rebuilt_never_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w8.
Qed.

Theorem plain_rebuilt_first_never_refines_observably :
  plain_rebuilt_first_never_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_rebuilt_first flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W6P.rebuilt_never_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w8.
Qed.

Theorem plain_analysis_within_reached_first :
  plain_analysis_within_reached_first_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hco HL Hcu.
  destruct (plain_analysis_within_rebuilt_first flag u e T cannot_change pdc
              Hpu Hcc Hpr Hco HL Hcu)
    as (r & Hok & Hw).
  exists r. split; [ exact Hok | ].
  apply needed_reached. apply W7P.rebuilt_needed. exact Hw.
Qed.

Theorem dead_handler_example : dead_handler_example_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split.
  { intros id Hid. apply (proj1 (among_In _ _)) in Hid. vm_compute in Hid.
    destruct Hid as [<- | []]; vm_compute; reflexivity. }
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    DeadHandlerExample.facts 60); vm_compute; reflexivity | ].
  split; vm_compute; reflexivity.
Qed.
