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

(* The proofs of FlambdaReaperUnboxingRefinesWithin9Spec.v. Nothing here
   needs review.

   [tupled_read]: the premises are computed. For a renaming [r] that
   [renaming_ok] allows, the check [facts_poison_ok] keeps the alias of
   [x30] to the parameter node of code 20 within the aliases of the tables
   with poison, and the parameter facts within those of the unit, so that
   [r] maps the parameter node of the first rebuilt unit to that of the
   unit ([param_node]); the node is then read from the field 0 of the
   tuple, where the first rebuilt unit gives the constant 7 to the field 0
   of [x15], and is in [reached_unused]; the usages of [x30] are not those
   of the constants. As in FlambdaReaperUnboxingRefinesWithin8Proofs.v,
   the checks are taken apart by lemmas on facts and tables that are not
   computed.

   [plain_reached_usages], [plain_read_usages]: the relation of the two
   runs of FlambdaReaperUnboxingRefinesWithin8SimProofs.v, with no
   argument given poison, and [plain_unit_reads_rest], the proof of
   [plain_unit_poison_reads_sim] of
   FlambdaReaperUnboxingRefinesWithin6PoisonProofs.v with no any usage of
   the constants asked. Where the constants have no any usage, a field
   given a constant to a block with any usage is a field of the unit, whose
   rule gives the constants any usage, or a field given poison, whose node
   or field would have a use ([field_constant]); a constant argument is an
   argument of the unit, whose call has a use, and a call with any source
   gives the constants any usage ([argument_constant]). The other parts
   are those of [rebuilt_of_reads] of
   FlambdaReaperUnboxingRefinesWithin6Proofs.v ([reached_of_rest],
   [read_of_rest]).

   [reached_read]: [read_of_reached] of
   FlambdaReaperUnboxingRefinesWithin9PoisonProofs.v; the statements of
   the new check: those of FlambdaReaperUnboxingRefinesWithin8Proofs.v
   with [read_closed_graph] in place of [reached_closed_graph]. The
   examples are computed. *)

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
  FlambdaReaperUnboxingRefinesWithin9Spec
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
  FlambdaReaperUnboxingRefinesWithin8SimProofs
  FlambdaReaperUnboxingRefinesWithin8Proofs
  FlambdaReaperUnboxingRefinesWithin9PoisonProofs.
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
  Abbreviation in_rename3 := in_rename3 (only parsing).
  Abbreviation inb_In := inb_In (only parsing).
  Abbreviation renamed_all_constants := renamed_all_constants (only parsing).
  Abbreviation P_has_usage := P_has_usage (only parsing).
  Abbreviation unused_has_usage := unused_has_usage (only parsing).
  Abbreviation P_has_source_S := P_has_source_S (only parsing).
  Abbreviation P_has_source_U := P_has_source_U (only parsing).
  Abbreviation in_unused := in_unused (only parsing).
  Abbreviation P_any_source := P_any_source (only parsing).
  Abbreviation P_any_usage := P_any_usage (only parsing).
  Abbreviation poison_argument_spec := poison_argument_spec (only parsing).
  Abbreviation poison_constructor_spec :=
    poison_constructor_spec (only parsing).
  Abbreviation facts_poison_graph := facts_poison_graph (only parsing).
  Abbreviation poison_graph := poison_graph (only parsing).
  Abbreviation flow_reach2_used := flow_reach2_used (only parsing).
  Abbreviation over_reach_used := over_reach_used (only parsing).
  Abbreviation rem_reach_used := rem_reach_used (only parsing).
  Abbreviation P_any_source_false := P_any_source_false (only parsing).
  Abbreviation P_alias := P_alias (only parsing).
End W3P.
Module W6P.
  Import FlambdaReaperUnboxingRefinesWithin6Proofs.
  Abbreviation aliases_of_callees := aliases_of_callees (only parsing).
  Abbreviation facts_poison_of_within := facts_poison_of_within (only parsing).
  Abbreviation rebuilt_graph_renamed := rebuilt_graph_renamed (only parsing).
End W6P.
Module W6PP.
  Import FlambdaReaperUnboxingRefinesWithin6PoisonProofs.
  Abbreviation all_good := all_good (only parsing).
  Abbreviation ag_resolve := ag_resolve (only parsing).
  Abbreviation ag_add := ag_add (only parsing).
  Abbreviation prepare_fold_facts := prepare_fold_facts (only parsing).
  Abbreviation shape_traverse := shape_traverse (only parsing).
  Abbreviation ag_traverse_bindings := ag_traverse_bindings (only parsing).
  Abbreviation ag_prepare_bindings := ag_prepare_bindings (only parsing).
  Abbreviation ag_start := ag_start (only parsing).
  Abbreviation good := good (only parsing).
  Abbreviation nodes_constructor := nodes_constructor (only parsing).
End W6PP.
Module W7P.
  Import FlambdaReaperUnboxingRefinesWithin7Proofs.
  Abbreviation plain_callees_used := plain_callees_used (only parsing).
End W7P.
Module W8PP.
  Import FlambdaReaperUnboxingRefinesWithin8PoisonProofs.
  Abbreviation in_reached := in_reached (only parsing).
  Abbreviation asked_reader := asked_reader (only parsing).
  Abbreviation reached_poison_ok_spec := reached_poison_ok_spec (only parsing).
  Abbreviation of_P0 := of_P0 (only parsing).
  Abbreviation asked_aias := asked_aias (only parsing).
End W8PP.
Module W8S.
  Import FlambdaReaperUnboxingRefinesWithin8SimProofs.
  Abbreviation plain_unit_facts_rebuilt :=
    plain_unit_facts_rebuilt (only parsing).
  Abbreviation args_kept_rebuilt := args_kept_rebuilt (only parsing).
End W8S.
Module W8P.
  Import FlambdaReaperUnboxingRefinesWithin8Proofs.
  Abbreviation s_alias_tables := s_alias_tables (only parsing).
  Abbreviation pairs_of_x30 := pairs_of_x30 (only parsing).
  Abbreviation poison_ok_parts := poison_ok_parts (only parsing).
  Abbreviation in_rename_alias := in_rename_alias (only parsing).
  Abbreviation in_rename_param := in_rename_param (only parsing).
  Abbreviation plain_analysis_within_reached_first :=
    plain_analysis_within_reached_first (only parsing).
End W8P.
Module W9PP.
  Import FlambdaReaperUnboxingRefinesWithin9PoisonProofs.
  Abbreviation of_P0 := of_P0 (only parsing).
  Abbreviation asked_aias := asked_aias (only parsing).
  Abbreviation read_of_reached := read_of_reached (only parsing).
  Abbreviation read_poison_ok_spec := read_poison_ok_spec (only parsing).
  Abbreviation read_closed_graph := read_closed_graph (only parsing).
  Abbreviation read_local_reads_used := read_local_reads_used (only parsing).
  Abbreviation read_reach := read_reach (only parsing).
End W9PP.
Module TRE.
  Import TupledReadExample.
  Abbreviation facts := facts (only parsing).
  Abbreviation tables := tables (only parsing).
  Abbreviation unit_expr := unit_expr (only parsing).
  Abbreviation facts1 := facts1 (only parsing).
End TRE.

(* ======================================================================== *)
(* A parameter of tupled code read where a block holds a constant           *)
(* ======================================================================== *)

Local Abbreviation consts := Node_all_constants.
Local Abbreviation x30 := (Node_variable 30%positive).
Local Abbreviation p20 := (Node_made 6).
Local Abbreviation t20 := (Node_made 9).

Lemma in_rename_accessor (r : list (node * node)) (F1 : facts) (a : node)
    (relation : field) (b : node) :
  (a, relation, b) ∈ f_accessor F1 ->
  (renamed r a, relation, renamed r b) ∈ f_accessor (rename_facts r F1).
Proof. intros H. exact (W3P.in_rename3 r _ _ _ _ H). Qed.

Lemma in_rename_constructor (r : list (node * node)) (F1 : facts) (a : node)
    (relation : field) (b : node) :
  (a, relation, b) ∈ f_constructor F1 ->
  (renamed r a, relation, renamed r b) ∈ f_constructor (rename_facts r F1).
Proof. intros H. exact (W3P.in_rename3 r _ _ _ _ H). Qed.

(* The nodes that [x30] may be aliased to in the tables with poison, and
   the parameter nodes of the unit at position 0, read off the computed
   lists by a boolean check (no hypothesis is reduced). *)
Lemma x30_alias (m : node) :
  mem_pair x30 m (f_alias TRE.facts)
  || s_alias (solution_of_tables (poisoned_tables TRE.facts TRE.tables))
       x30 m
  = true ->
  m = p20 ∨ m = consts.
Proof.
  rewrite W8P.s_alias_tables. intros H.
  apply orb_true_iff in H as [H | H]; refine (W8P.pairs_of_x30 _ _ _ H);
    vm_compute; reflexivity.
Qed.

Lemma param_at_0 (b m : node) :
  (b, 0, m) ∈ f_parameter TRE.facts -> m = p20 ∨ m = t20.
Proof.
  intros H.
  assert (Hl : forallb (fun '(_, i, n) => negb (Nat.eqb i 0)
                                          || node_eqb n p20
                                          || node_eqb n t20)
                 (f_parameter TRE.facts) = true)
    by (vm_compute; reflexivity).
  rewrite forallb_forall in Hl. specialize (Hl _ H). cbv beta iota in Hl.
  rewrite Nat.eqb_refl in Hl. cbn [negb orb] in Hl.
  apply orb_true_iff in Hl as [Hl | Hl]; apply node_eqb_eq in Hl;
    [ left | right ]; exact Hl.
Qed.

Lemma reached_parts (is_local : field -> bool) (r : list (node * node))
    (F1 F : facts) (T : tables) :
  analysis_within_reached is_local r F1 F T = true ->
  reached_poison_ok F T (rename_facts r F1) is_local = true
  ∧ facts_poison_ok is_local F T (rename_facts r F1) = true.
Proof.
  unfold analysis_within_reached. intros H.
  apply andb_true_iff in H. exact H.
Qed.

(* A renaming that keeps the facts of the first rebuilt unit within those
   of the unit maps the parameter node of code 20 to that of the unit. *)
Lemma param_node (r : list (node * node)) :
  renaming_ok r TRE.unit_expr = true ->
  facts_poison_ok (fun _ => false) TRE.facts TRE.tables
    (rename_facts r TRE.facts1) = true ->
  renamed r p20 = p20.
Proof.
  intros Hr Hf. destruct (W8P.poison_ok_parts _ _ _ _ Hf) as [Hal Hpa].
  assert (Hv : renamed r x30 = x30).
  { apply (W2P.renamed_variable r TRE.unit_expr 30%positive Hr).
    apply (proj1 (among_In _ _)). vm_compute. reflexivity. }
  assert (Ha : (x30, p20) ∈ f_alias TRE.facts1)
    by (apply (proj1 (mem_pair_In _ _ _)); vm_compute; reflexivity).
  apply (W8P.in_rename_alias r) in Ha. rewrite Hv in Ha.
  rewrite forallb_forall in Hal. specialize (Hal _ Ha).
  assert (Hp : (Node_made 7, 0, p20) ∈ f_parameter TRE.facts1)
    by (apply (W3P.inb_In node_nat_node_eq_dec); vm_compute; reflexivity).
  apply (W8P.in_rename_param r) in Hp.
  pose proof (list_within_In _ _ _ Hpa _ Hp) as Hp'.
  destruct (x30_alias _ Hal) as [E | E]; [ exact E | ].
  destruct (param_at_0 _ _ Hp') as [E' | E'];
    rewrite E in E'; discriminate E'.
Qed.

Theorem tupled_read : tupled_read_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split.
  { intros id Hid. apply (proj1 (among_In _ _)) in Hid. vm_compute in Hid.
    destruct Hid as [<- | []]; vm_compute; reflexivity. }
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    TRE.facts 80); vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  intros r Hr.
  destruct (analysis_within_reached (fun _ => false) r TRE.facts1 TRE.facts
              TRE.tables) eqn:E; [ exfalso | reflexivity ].
  destruct (reached_parts _ _ _ _ _ E) as [Hn Hf].
  pose proof (param_node r Hr Hf) as Hm.
  assert (Ha : (p20, Field_block 0 Value, t20) ∈ f_accessor TRE.facts1)
    by (apply (W3P.inb_In node_field_node_eq_dec); vm_compute; reflexivity).
  apply (in_rename_accessor r) in Ha. rewrite Hm in Ha.
  assert (Hc : (Node_variable 15%positive, Field_block 0 Value, consts)
               ∈ f_constructor TRE.facts1)
    by (apply (W3P.inb_In node_field_node_eq_dec); vm_compute; reflexivity).
  apply (in_rename_constructor r) in Hc.
  rewrite (W3P.renamed_all_constants r TRE.unit_expr Hr) in Hc.
  assert (HN : p20 ∈ reached_unused TRE.facts TRE.tables
                       (rename_facts r TRE.facts1)).
  { apply (proj2 (W8PP.in_reached _ _ _ p20)). split.
    - apply (proj1 (mem_node_In _ _)). vm_compute. reflexivity.
    - exact (W8PP.asked_reader _ _ _ _ _ _ _ Ha Hc). }
  destruct (W8PP.reached_poison_ok_spec _ _ _ _ Hn) as (Hcu & _).
  assert (Hu : s_usages (solution_of_tables TRE.tables) p20 x30 = true)
    by (vm_compute; reflexivity).
  assert (Hc0 : s_any_usage (solution_of_tables TRE.tables) consts = false)
    by (vm_compute; reflexivity).
  pose proof (Hcu _ _ Hu HN Hc0) as H. revert H. vm_compute. discriminate.
Qed.

(* ======================================================================== *)
(* What is left of the check for the class                                  *)
(* ======================================================================== *)

(* [unit_poison_reads_ok] of FlambdaReaperUnboxingRefinesWithin6Spec.v but
   the any usage of the constants. *)
Definition reads_rest (is_local : field -> bool) (F : facts) (T : tables)
    : bool :=
  let P := solution_of_tables (poisoned_tables F T) in
  let unused := fun n => mem_node n (unused_nodes F T) in
  forallb
    (fun '(f, _, b) =>
       (negb (unused f) || s_has_usage P b)
       && (negb (unused b) || s_any_usage P f))
    (f_argument F)
  && forallb (fun '(b, _, f) => negb (unused f) || s_has_source P b)
       (f_constructor F)
  && forallb (fun '(_, relation, b) => negb (unused b && is_local relation))
       (f_accessor F).

(* The proof of [plain_unit_poison_reads_sim] of
   FlambdaReaperUnboxingRefinesWithin6PoisonProofs.v, which reads the any
   usage of the constants only for the first part of
   [unit_poison_reads_ok]. It reads of the tables only that they are
   closed and pass [check_field_used_exact], as least tables and those of
   the compiler's schedule do. *)
Lemma plain_unit_reads_rest_g (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (pdc : bool) :
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  check_closed (fun _ => false) (traverse_unit flag u e) T = true ->
  check_field_used_exact (fun _ => false) (traverse_unit flag u e) T
  = true ->
  reads_rest (fun _ => false) (traverse_unit flag u e) T = true.
Proof.
  intros Hpu Hpr Hcl Hex.
  set (F := traverse_unit flag u e) in *.
  set (S := solution_of_tables T) in *.
  set (syms := static_names symbols_of_binding e).
  set (A := unit_end syms (traverse (unit_env flag u e) e start_acc)).
  assert (HF : F = facts_of_list (acc_facts A))
    by exact (traverse_unit_eq flag u e).
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound _ F T Hcl)
    as HS0.
  rewrite HF in HS0.
  set (Lfin := acc_facts A) in *.
  assert (Hend : ∀ a, incl (acc_facts (unit_end syms a)) Lfin ->
                 W6PP.all_good T a -> W6PP.all_good T (unit_end syms a)).
  { intros a Hinc H. unfold unit_end in *.
    apply (W6PP.ag_resolve Lfin T HS0); [ exact Hinc | ].
    apply W6PP.ag_add; [ exact H | intros g [<- | []]; exact I ]. }
  assert (Hc0 : Fact_any_source Node_all_constants ∈ acc_facts start_acc)
    by (cbn; right; left; reflexivity).
  assert (Hgood : W6PP.all_good T A
                  ∧ Fact_any_source Node_all_constants ∈ Lfin).
  { unfold Lfin, A in *. clear Lfin A.
    destruct (plain_unit_cases e Hpu)
      as [(bs & body & Ee & Hpb & Hd & Hb) | Hplain].
    - subst e. cbn [traverse] in HS0 |- *.
      set (env := unit_env flag u (Let_static bs body)) in *.
      rewrite (static_fold_id env bs (plain_no_symbol bs Hpb)) in HS0 |- *.
      set (P0 := List.fold_left (fun a b => prepare_binding b a) bs start_acc)
        in *.
      set (B0 := List.fold_left (fun a b => traverse_binding env b a) bs P0)
        in *.
      set (C0 := traverse env body B0) in *.
      assert (G1 : grows B0 C0) by (apply (proj1 grows_traverse); exact Hb).
      assert (G2 : grows P0 B0).
      { apply grows_fold. intros a' b' Hb'.
        rewrite forallb_forall in Hpb. specialize (Hpb b' Hb').
        destruct b' as [id' c' | id' | s' k']; cbn in Hpb |- *;
          try apply grows_refl; try discriminate Hpb.
        exact (grows_traverse_code env id' c' a' Hpb). }
      assert (I3 : incl (acc_facts C0) (acc_facts (unit_end syms C0)))
        by apply grows_facts, grows_unit_end.
      assert (Hconsts : Fact_any_source Node_all_constants
                        ∈ acc_facts (unit_end syms C0)).
      { apply I3. apply (grows_facts _ _ G1). apply (grows_facts _ _ G2).
        apply W6PP.prepare_fold_facts. exact Hc0. }
      split; [ | exact Hconsts ].
      unfold plain_rebuild in Hpr. cbv beta zeta iota in Hpr.
      apply andb_true_iff in Hpr as [Hprs Hprb0].
      rewrite forallb_forall in Hprs.
      apply Hend; [ cbn [traverse];
                    rewrite (static_fold_id env bs (plain_no_symbol bs Hpb));
                    apply incl_refl | ].
      apply (proj1 (W6PP.shape_traverse _ T HS0 Hconsts F pdc
                      (should_preserve_of_flag flag)
                      (static_names code_ids_bound (Let_static bs body))
                      (unit_code_ids_prepared (Let_static bs body)))
               body Hb [] env B0 Hprb0 I3).
      apply (W6PP.ag_traverse_bindings _ T HS0 Hconsts F pdc
               (should_preserve_of_flag flag)
               (static_names code_ids_bound (Let_static bs body))
               (unit_code_ids_prepared (Let_static bs body)) env bs Hpb).
      + intros id c Hin. exact (Hprs _ Hin).
      + eapply incl_tran; [ apply grows_facts; exact G1 | exact I3 ].
      + apply (W6PP.ag_prepare_bindings _ T HS0 bs start_acc);
          [ | apply W6PP.ag_start ].
        eapply incl_tran; [ apply grows_facts; exact G2 | ].
        eapply incl_tran; [ apply grows_facts; exact G1 | exact I3 ].
    - set (env := unit_env flag u e) in *.
      set (C0 := traverse env e start_acc) in *.
      assert (G1 : grows start_acc C0)
        by (apply (proj1 grows_traverse); exact Hplain).
      assert (I3 : incl (acc_facts C0) (acc_facts (unit_end syms C0)))
        by apply grows_facts, grows_unit_end.
      assert (Hconsts : Fact_any_source Node_all_constants
                        ∈ acc_facts (unit_end syms C0))
        by (apply I3; apply (grows_facts _ _ G1); exact Hc0).
      split; [ | exact Hconsts ].
      rewrite (plain_rebuild_term F S pdc _ e Hplain) in Hpr.
      apply Hend; [ apply incl_refl | ].
      apply (proj1 (W6PP.shape_traverse _ T HS0 Hconsts F pdc
                      (should_preserve_of_flag flag)
                      (static_names code_ids_bound e)
                      (unit_code_ids_prepared e))
               e Hplain [] env start_acc Hpr I3).
      apply W6PP.ag_start. }
  destruct Hgood as [[Hg _] Hconsts].
  rewrite HF in Hex |- *.
  pose proof (FlambdaReaperSolutionProofs.check_field_used_exact_sound _ _ T
                Hex)
    as HE.
  unfold S in *. clear S.
  unfold reads_rest. cbv zeta. repeat (apply andb_true_iff; split).
  - apply forallb_forall. intros [[f0 i] b] Hin. apply fol_argument in Hin.
    pose proof (Hg _ Hin) as Hb. cbn [W6PP.good] in Hb.
    apply andb_true_iff. split.
    + rewrite (W3P.P_has_usage _ T b), Hb, orb_true_r. reflexivity.
    + destruct (mem_node b (unused_nodes (facts_of_list Lfin) T)) eqn:E;
        [ | reflexivity ].
      apply mem_node_In in E. rewrite (W3P.unused_has_usage _ T b E) in Hb.
      discriminate Hb.
  - apply forallb_forall. intros [[b rel] f0] Hin0.
    pose proof Hin0 as Hin. apply fol_constructor in Hin.
    assert (Hcons : g_constructor (graph_of_facts (facts_of_list Lfin)) b rel
                      f0) by exact Hin0.
    pose proof (Hg _ Hin) as Hb. cbn [W6PP.good] in Hb.
    destruct (mem_node f0 (unused_nodes (facts_of_list Lfin) T)) eqn:Ef;
      [ cbn [negb orb] | reflexivity ].
    destruct Hb as [Hs | (bn & -> & Hbox)];
      [ apply W3P.P_has_source_S; exact Hs | ].
    destruct (s_has_usage (solution_of_tables T) b) eqn:Hub.
    + exfalso. specialize (Hbox eq_refl). apply mem_node_In in Ef.
      pose proof (W3P.unused_has_usage _ T f0 Ef) as Hf0.
      destruct (HE b (Field_boxed_number bn) Hbox) as (from & _ & Hcases).
      destruct (s_any_usage (solution_of_tables T) b) eqn:Ea.
      * rewrite (has_usage_any _ _ _ HS0 f0
                   (any_usage_constructor _ _ _ HS0 b _ f0 Ea Hcons eq_refl))
          in Hf0.
        discriminate Hf0.
      * destruct Hcases as [[Ha _] | [(usage & v & Hu & Hacc & Hv)
                                    | [(x & Ha & _)
                                      | (usage & v & _ & Hl & _)]]];
          [ congruence | | congruence | discriminate Hl ].
        pose proof (alias_constructor_usage _ _ _ HS0 b usage _ v f0 Hcons Hu
                      Ea Hacc) as Hal.
        rewrite (has_usage_alias _ _ _ HS0 v f0 Hv Hal) in Hf0.
        discriminate Hf0.
    + apply W3P.P_has_source_U. apply W3P.in_unused.
      split; [ apply in_app_iff; right;
               exact (W6PP.nodes_constructor _ b _ f0 Hin0) | exact Hub ].
  - apply forallb_forall. intros [[t rel] b] _. rewrite andb_false_r.
    reflexivity.
Qed.

(* For least tables. *)
Theorem plain_unit_reads_rest (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (pdc : bool) :
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  FlambdaReaperLeastSpec.least_solution (fun _ => false)
    (traverse_unit flag u e) T ->
  reads_rest (fun _ => false) (traverse_unit flag u e) T = true.
Proof.
  intros Hpu Hpr HL.
  exact (plain_unit_reads_rest_g flag u e T pdc Hpu Hpr (proj1 HL)
           (FlambdaReaperLeastProofs.least_field_used_exact _ _ T HL)).
Qed.

(* The check gives [reached_usages_ok]. *)
Lemma usages_of_reached (is_local : field -> bool) (F : facts) (T : tables)
    (FF : facts) :
  reached_poison_ok F T FF is_local = true -> reached_usages_ok F T FF = true.
Proof.
  intros H. unfold reached_poison_ok in H.
  apply andb_true_iff in H as [H _]. apply andb_true_iff in H as [H _].
  apply andb_true_iff in H as [H _]. apply andb_true_iff in H as [H _].
  unfold reached_constants_ok in H. unfold reached_usages_ok. cbv zeta.
  apply orb_true_iff in H as [H | H]; apply orb_true_iff;
    [ left; exact H | right ].
  apply andb_true_iff in H as [H _]. apply andb_true_iff in H as [H _].
  exact H.
Qed.

(* The new check gives [read_usages_ok]. *)
Lemma usages_of_read (is_local : field -> bool) (F : facts) (T : tables)
    (FF : facts) :
  read_poison_ok is_local F T FF = true ->
  read_usages_ok is_local F T FF = true.
Proof.
  intros H. unfold read_poison_ok in H.
  apply andb_true_iff in H as [H _]. apply andb_true_iff in H as [H _].
  apply andb_true_iff in H as [H _]. apply andb_true_iff in H as [H _].
  unfold read_constants_ok in H. unfold read_usages_ok.
  apply orb_true_iff in H as [H | H]; apply orb_true_iff;
    [ left; exact H | right ].
  apply andb_true_iff in H as [H _]. apply andb_true_iff in H as [H _].
  exact H.
Qed.

Section Rest.

Variable T : tables.
Variables L1 L : list fact.
Variable r : list (node * node).

Local Abbreviation F := (facts_of_list L).
Local Abbreviation FF := (rename_facts r (facts_of_list L1)).
Local Abbreviation S := (solution_of_tables T).
Local Abbreviation P := (solution_of_tables (poisoned_tables F T)).
Local Abbreviation U := (unused_nodes F T).

Hypothesis HL : least_solution (fun _ => false) F T.
Hypothesis Hok : ∀ g, g ∈ L1 -> fact_ok S False (rename_fact r g) L.
Hypothesis Hreads : reads_rest (fun _ => false) F T = true.
Hypothesis Hfp : facts_poison_ok (fun _ => false) F T FF = true.

(* A field given a constant by [FF], of a block with any usage, gives the
   constants any usage: the field is one of the unit, or a field whose
   node, or the field itself, has no use. *)
Lemma field_constant (b : node) (relation : field) :
  (b, relation, consts) ∈ f_constructor FF ->
  s_any_usage S b = true -> s_any_usage S consts = true.
Proof.
  intros Hin Hb.
  pose proof (check_closed_sound _ _ T (proj1 HL)) as HS.
  cbn [rename_facts f_constructor] in Hin.
  apply in_map_iff in Hin as ([[b0 rel'] f0] & Heq & Hin).
  injection Heq as Eb Erel Ef. subst b relation.
  apply fol_constructor in Hin.
  destruct (Hok _ Hin) as [H | (g & Hg & Hp)].
  - cbn [rename_fact map_fact] in H. rewrite Ef in H.
    apply fol_constructor in H.
    exact (any_usage_constructor _ _ _ HS _ rel' consts Hb H eq_refl).
  - cbn [rename_fact map_fact] in Hp. rewrite Ef in Hp.
    inversion Hp as [ | | b' fl s Hs Hsrc Hreal | | ]. subst.
    apply fol_constructor in Hg. exfalso. destruct Hs as [Hs | Hs].
    + pose proof (any_usage_constructor _ _ _ HS _ rel' s Hb Hg eq_refl)
        as Ha.
      rewrite (has_usage_any _ _ _ HS s Ha) in Hs. discriminate Hs.
    + rewrite (field_used_any_usage _ _ _ HS _ rel' s Hg Hb eq_refl) in Hs.
      discriminate Hs.
Qed.

(* A constant given as an argument by [FF] to a call with any source gives
   the constants any usage: no argument is given poison, and the call of
   an argument of the unit has a use. *)
Lemma argument_constant (i : nat) (w : node) :
  (consts, i, w) ∈ f_argument FF ->
  s_any_source P w = true -> s_any_usage S consts = true.
Proof.
  intros Hin Hw.
  pose proof (check_closed_sound _ _ T (proj1 HL)) as HS.
  cbn [rename_facts f_argument] in Hin.
  apply in_map_iff in Hin as ([[f0 i'] w0] & Heq & Hin).
  injection Heq as Ef Ei Ew. subst i w.
  apply fol_argument in Hin.
  destruct (Hok _ Hin) as [H | (g & Hg & Hp)].
  - cbn [rename_fact map_fact] in H. rewrite Ef in H.
    apply fol_argument in H.
    apply (W3P.P_any_source F T) in Hw as [Hw | Hw].
    + exact (any_usage_argument _ _ _ HS _ i' consts Hw H).
    + pose proof Hreads as Hu. unfold reads_rest in Hu. cbv zeta in Hu.
      apply andb_true_iff in Hu as [Hu _].
      apply andb_true_iff in Hu as [Har0 _].
      rewrite forallb_forall in Har0. specialize (Har0 _ H).
      cbv beta iota in Har0. apply andb_true_iff in Har0 as [_ Har0].
      rewrite (proj2 (mem_node_In _ _) Hw) in Har0. exact Har0.
  - exfalso. cbn [rename_fact map_fact] in Hp.
    inversion Hp as [ | | | s i'' w' HA | ]. exact HA.
Qed.

(* With no premise on the constants, the check is [reached_usages_ok]. *)
Lemma reached_of_rest :
  forallb
    (fun '(c, t, f) => negb (mem_node c U) || s_alias P t f)
    (f_alias_if_any_source FF)
  = true ->
  reached_poison_ok F T FF (fun _ => false) = reached_usages_ok F T FF.
Proof.
  intros Hal.
  destruct (reached_usages_ok F T FF) eqn:Eu.
  2: { destruct (reached_poison_ok F T FF (fun _ => false)) eqn:Ep;
         [ | reflexivity ].
       rewrite (usages_of_reached _ _ _ _ Ep) in Eu. discriminate Eu. }
  pose proof Hfp as Hf. unfold facts_poison_ok in Hf.
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf Har].
  apply andb_true_iff in Hf as [Hf Hc]. apply andb_true_iff in Hf as [_ Hac].
  rewrite forallb_forall in Har, Hc.
  pose proof Hreads as Hu. unfold reads_rest in Hu. cbv zeta in Hu.
  apply andb_true_iff in Hu as [Hu Hac0].
  apply andb_true_iff in Hu as [Har0 Hc0].
  rewrite forallb_forall in Har0, Hc0, Hac0.
  unfold reached_poison_ok.
  repeat (apply andb_true_iff; split).
  - unfold reached_constants_ok.
    destruct (s_any_usage P consts) eqn:Ec; [ reflexivity | ].
    cbn [orb]. unfold reached_usages_ok in Eu. cbv zeta in Eu.
    rewrite Ec in Eu. cbn [orb] in Eu. rewrite Eu. cbn [andb].
    apply andb_true_iff. split.
    + apply forallb_forall. intros [[b rel] f] Hin. cbv beta iota.
      destruct (node_eqb f consts) eqn:Ef; [ | reflexivity ].
      apply node_eqb_eq in Ef. subst f. cbn [negb orb].
      destruct (s_any_usage P b) eqn:Eb; [ | reflexivity ].
      exfalso. rewrite (W3P.P_any_usage F T consts),
                 (field_constant b rel Hin Eb) in Ec.
      discriminate Ec.
    + apply forallb_forall. intros [[f i] w] Hin. cbv beta iota.
      destruct (node_eqb f consts) eqn:Ef; [ | reflexivity ].
      apply node_eqb_eq in Ef. subst f. cbn [negb orb].
      destruct (s_any_source P w) eqn:Ew; [ | reflexivity ].
      exfalso. rewrite (W3P.P_any_usage F T consts),
                 (argument_constant i w Hin Ew) in Ec.
      discriminate Ec.
  - rewrite forallb_forall in Hal |- *. intros [[c t] f] Hin.
    specialize (Hal _ Hin). cbv beta iota in Hal |- *.
    destruct (mem_node c (unused_nodes F T)); [ | reflexivity ].
    cbn [negb orb] in Hal |- *.
    exact (W8PP.of_P0 F T FF t f (W8PP.asked_aias F T FF c t f Hin) Hal).
  - apply forallb_forall. intros [[f i] w] Hin.
    specialize (Har _ Hin). cbv beta iota in Har.
    destruct (inb node_nat_node_eq_dec (f, i, w) (f_argument F)) eqn:Ein.
    + exact (Har0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Har.
      destruct (W3P.poison_argument_spec F T _ _ _ Har) as (-> & _ & Hw & _).
      rewrite Hw, orb_true_r. cbn [andb].
      destruct (mem_node w (unused_nodes F T)) eqn:Ew; [ | reflexivity ].
      exfalso. apply mem_node_In in Ew.
      rewrite (W3P.P_has_usage F T w), (W3P.unused_has_usage F T w Ew) in Hw.
      discriminate Hw.
  - apply forallb_forall. intros [[b relation] f] Hin.
    specialize (Hc _ Hin). cbv beta iota in Hc.
    destruct (inb node_field_node_eq_dec (b, relation, f) (f_constructor F))
      eqn:Ein.
    + exact (Hc0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Hc.
      destruct (W3P.poison_constructor_spec (fun _ => false) F T _ _ _ Hc)
        as (_ & _ & _ & Hs & _).
      rewrite Hs, orb_true_r. reflexivity.
  - apply forallb_forall. intros [[t relation] b] Hin.
    exact (Hac0 _ (list_within_In _ _ _ Hac _ Hin)).
Qed.

(* With no premise on the constants, the new check is [read_usages_ok]. *)
Lemma read_of_rest :
  forallb
    (fun '(c, t, f) => negb (mem_node c U) || s_alias P t f)
    (f_alias_if_any_source FF)
  = true ->
  read_poison_ok (fun _ => false) F T FF
  = read_usages_ok (fun _ => false) F T FF.
Proof.
  intros Hal.
  destruct (read_usages_ok (fun _ => false) F T FF) eqn:Eu.
  2: { destruct (read_poison_ok (fun _ => false) F T FF) eqn:Ep;
         [ | reflexivity ].
       rewrite (usages_of_read _ _ _ _ Ep) in Eu. discriminate Eu. }
  pose proof Hfp as Hf. unfold facts_poison_ok in Hf.
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf _]. apply andb_true_iff in Hf as [Hf _].
  apply andb_true_iff in Hf as [Hf Har].
  apply andb_true_iff in Hf as [Hf Hc]. apply andb_true_iff in Hf as [_ Hac].
  rewrite forallb_forall in Har, Hc.
  pose proof Hreads as Hu. unfold reads_rest in Hu. cbv zeta in Hu.
  apply andb_true_iff in Hu as [Hu Hac0].
  apply andb_true_iff in Hu as [Har0 Hc0].
  rewrite forallb_forall in Har0, Hc0, Hac0.
  unfold read_poison_ok.
  repeat (apply andb_true_iff; split).
  - unfold read_constants_ok.
    destruct (s_any_usage P consts) eqn:Ec; [ reflexivity | ].
    cbn [orb]. unfold read_usages_ok in Eu. cbv zeta in Eu.
    rewrite Ec in Eu. cbn [orb] in Eu. rewrite Eu. cbn [andb].
    apply andb_true_iff. split.
    + apply forallb_forall. intros [[b rel] f] Hin. cbv beta iota.
      destruct (node_eqb f consts) eqn:Ef; [ | reflexivity ].
      apply node_eqb_eq in Ef. subst f. cbn [negb orb].
      destruct (s_any_usage P b) eqn:Eb; [ | reflexivity ].
      exfalso. rewrite (W3P.P_any_usage F T consts),
                 (field_constant b rel Hin Eb) in Ec.
      discriminate Ec.
    + apply forallb_forall. intros [[f i] w] Hin. cbv beta iota.
      destruct (node_eqb f consts) eqn:Ef; [ | reflexivity ].
      apply node_eqb_eq in Ef. subst f. cbn [negb orb].
      destruct (s_any_source P w) eqn:Ew; [ | reflexivity ].
      exfalso. rewrite (W3P.P_any_usage F T consts),
                 (argument_constant i w Hin Ew) in Ec.
      discriminate Ec.
  - rewrite forallb_forall in Hal |- *. intros [[c t] f] Hin.
    specialize (Hal _ Hin). cbv beta iota in Hal |- *.
    destruct (mem_node c (unused_nodes F T)); [ | reflexivity ].
    cbn [negb orb] in Hal |- *.
    exact (W9PP.of_P0 (fun _ => false) F T FF t f
             (W9PP.asked_aias (fun _ => false) F T FF c t f Hin) Hal).
  - apply forallb_forall. intros [[f i] w] Hin.
    specialize (Har _ Hin). cbv beta iota in Har.
    destruct (inb node_nat_node_eq_dec (f, i, w) (f_argument F)) eqn:Ein.
    + exact (Har0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Har.
      destruct (W3P.poison_argument_spec F T _ _ _ Har) as (-> & _ & Hw & _).
      rewrite Hw, orb_true_r. cbn [andb].
      destruct (mem_node w (unused_nodes F T)) eqn:Ew; [ | reflexivity ].
      exfalso. apply mem_node_In in Ew.
      rewrite (W3P.P_has_usage F T w), (W3P.unused_has_usage F T w Ew) in Hw.
      discriminate Hw.
  - apply forallb_forall. intros [[b relation] f] Hin.
    specialize (Hc _ Hin). cbv beta iota in Hc.
    destruct (inb node_field_node_eq_dec (b, relation, f) (f_constructor F))
      eqn:Ein.
    + exact (Hc0 _ (W3P.inb_In _ _ _ Ein)).
    + cbn [orb] in Hc.
      destruct (W3P.poison_constructor_spec (fun _ => false) F T _ _ _ Hc)
        as (_ & _ & _ & Hs & _).
      rewrite Hs, orb_true_r. reflexivity.
  - apply forallb_forall. intros [[t relation] b] Hin.
    exact (Hac0 _ (list_within_In _ _ _ Hac _ Hin)).
Qed.

End Rest.

Theorem plain_reached_usages : plain_reached_usages_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hco HL.
  pose proof (plain_unit_reads_rest flag u e T pdc Hpu Hpr HL) as Hreads.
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
  unfold analysis_within_reached. rewrite Hfp, andb_true_r.
  exact (reached_of_rest T L1 L r HL Hok Hreads Hfp Hal).
Qed.

(* The code ids of a computed unit are in its table [cannot_change]. *)
Ltac code_ids_tac :=
  intros id Hid; apply (proj1 (among_In _ _)) in Hid; vm_compute in Hid;
  repeat (destruct Hid as [<- | Hid]; [ vm_compute; reflexivity | ]);
  destruct Hid.

Ltac plain_example_tac fuel :=
  unfold plain_no_constants;
  split; [ vm_compute; reflexivity | ];
  split; [ code_ids_tac | ];
  split; [ vm_compute; reflexivity | ];
  split; [ vm_compute; reflexivity | ];
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound
                    (fun _ => false) _ fuel);
           vm_compute; reflexivity | ];
  vm_compute; reflexivity.

Theorem plain_examples : plain_examples_statement.
Proof.
  split; [ plain_example_tac 80 | ].
  split; [ plain_example_tac 40 | ].
  split; [ plain_example_tac 60 | ].
  split; [ plain_example_tac 40 | ].
  plain_example_tac 80.
Qed.

(* ======================================================================== *)
(* Readers asked a constant only by the blocks that they read               *)
(* ======================================================================== *)

Theorem reached_read : reached_read_statement.
Proof.
  intros is_local r F1 F T Hw. unfold analysis_within_reached in Hw.
  apply andb_true_iff in Hw as [Hu Hf].
  unfold analysis_within_read. rewrite Hf, andb_true_r.
  exact (W9PP.read_of_reached is_local F T _ Hu).
Qed.

Theorem read_closed : read_closed_statement.
Proof.
  intros is_local r F1 F T Hw Hc Hl.
  unfold analysis_within_read in Hw. apply andb_true_iff in Hw as [Hu Hf].
  destruct (W9PP.read_poison_ok_spec is_local F T _ Hu)
    as (Hcu & Hcc & Hca & Haias & Harf & Harb & Hcons & Hacc).
  pose proof (W6P.rebuilt_graph_renamed is_local r F1 F T Hf) as Hg.
  pose proof (pull_tables_pulls r
                (read_tables is_local F T (rename_facts r F1)))
    as Hp.
  pose proof (check_closed_sound is_local _ _ Hc) as HS.
  split.
  - exact (closed_renamed r is_local _ _ _ _ Hp Hg
             (W9PP.read_closed_graph is_local F T _ HS Haias Harf Harb
                Hcons Hacc Hcu Hcc Hca)).
  - exact (local_reads_used_renamed r is_local _ _ _ _ Hp Hg
             (W9PP.read_local_reads_used is_local F T _ Hacc
                (FlambdaReaperLocalFieldsProofs.check_local_reads_used_sound
                   is_local _ _ Hl))).
Qed.

Theorem read_used_reach_covered : read_used_reach_covered_statement.
Proof.
  intros is_local r F1 F T e Hok Hw.
  rewrite W9PP.read_reach.
  unfold analysis_within_read in Hw. apply andb_true_iff in Hw as [_ Hf].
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

Theorem read_flow3_refines_cc :
  read_flow3_refines_cc_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hfrag Hclosed Hlrs Hfrag1 Hok Hw Hcalls Hcheck.
  destruct (read_closed is_local r _ _ T Hw Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (tables_flow3_refines_cc flag is_local u e T _ cannot_change
           dominated to_unbox pdc nr Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1
           Hcalls (read_used_reach_covered is_local r _ _ T e Hok
              Hw) Hcheck).
Qed.

Theorem read_flow3_observably_local :
  read_flow3_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (read_flow3_refines_cc flag is_local u e T cannot_change
              dominated to_unbox pdc nr r Hslots Hfrag Hclosed Hlrs Hfrag1
              Hok Hw Hcalls Hcheck)).
Qed.

Theorem read_flow3_refines_observably :
  read_flow3_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (read_flow3_observably_local flag is_local u e T
           cannot_change
           dominated to_unbox pdc nr r Hslots Hfrag Hany Hrk Hwf Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hok Hw Hcalls Hcheck).
Qed.

Theorem read_never_refines_cc :
  read_never_refines_cc_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hfrag Hclosed Hlrs Hfrag1 Hok Hw Hcalls Hcheck.
  destruct (read_closed is_local r _ _ T Hw Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (tables_never_refines_cc flag is_local u e T _ cannot_change
           dominated to_unbox pdc Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1
           Hcalls (read_used_reach_covered is_local r _ _ T e Hok
              Hw) Hcheck).
Qed.

Theorem read_never_observably_local :
  read_never_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (read_never_refines_cc flag is_local u e T cannot_change
              dominated to_unbox pdc r Hslots Hfrag Hclosed Hlrs Hfrag1
              Hok Hw Hcalls Hcheck)).
Qed.

Theorem read_never_refines_observably :
  read_never_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (read_never_observably_local flag is_local u e T
           cannot_change
           dominated to_unbox pdc r Hslots Hfrag Hany Hrk Hwf Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hok Hw Hcalls Hcheck).
Qed.

Theorem plain_read_usages : plain_read_usages_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hco HL.
  pose proof (plain_unit_reads_rest flag u e T pdc Hpu Hpr HL) as Hreads.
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
  unfold analysis_within_read. rewrite Hfp, andb_true_r.
  exact (read_of_rest T L1 L r HL Hok Hreads Hfp Hal).
Qed.

Theorem read_examples : read_examples_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; vm_compute; reflexivity.
Qed.

Theorem plain_analysis_within_read_first :
  plain_analysis_within_read_first_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hco HL Hcu.
  destruct (W8P.plain_analysis_within_reached_first flag u e T cannot_change
              pdc Hpu Hcc Hpr Hco HL Hcu)
    as (r & Hok & Hw).
  exists r. split; [ exact Hok | ].
  exact (reached_read _ _ _ _ _ Hw).
Qed.

(* ======================================================================== *)
(* An argument given poison                                                 *)
(* ======================================================================== *)

Theorem dropped_argument_example : dropped_argument_example_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split; [ code_ids_tac | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    DroppedArgExample.facts 80); vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; vm_compute; reflexivity.
Qed.

Theorem unused_argument_poison : unused_argument_poison_statement.
Proof.
  intros is_local F T s i w Hc Hin Hs Hw.
  pose proof (check_closed_sound is_local F T Hc) as HS.
  unfold poison_argument_ok.
  repeat (apply andb_true_iff; split).
  - apply node_eqb_refl.
  - apply existsb_exists. exists (s, i, w). split; [ exact Hin | ].
    cbv beta iota. rewrite Nat.eqb_refl, node_eqb_refl. reflexivity.
  - exact Hw.
  - apply forallb_forall. intros [[b i'] t] Hp. cbv beta iota.
    destruct (Nat.eqb i' i) eqn:Ei; [ | reflexivity ].
    apply Nat.eqb_eq in Ei. subst i'. cbn [andb].
    destruct ((s_usages (solution_of_tables (poisoned_tables F T)) b w
               && negb (s_any_usage
                          (solution_of_tables (poisoned_tables F T)) b))
              || (s_sources (solution_of_tables (poisoned_tables F T)) w b
                  && negb (s_any_source
                             (solution_of_tables (poisoned_tables F T)) w)))
      eqn:Ec; [ | reflexivity ].
    cbn [negb orb].
    assert (Hal : s_alias (solution_of_tables T) t s = true).
    { apply orb_true_iff in Ec as [Ec | Ec];
        apply andb_true_iff in Ec as [E1 E2]; apply negb_true_iff in E2.
      - exact (alias_parameter_usage _ _ _ HS b w i t s Hp E1 E2 Hin).
      - apply (W3P.P_any_source_false F T) in E2 as [E2 _].
        exact (alias_argument_source _ _ _ HS w b i t s Hin E1 E2 Hp). }
    apply (W3P.P_alias F T). right. split; [ reflexivity | ].
    apply W3P.in_unused. split.
    + apply in_app_iff. right. unfold nodes_of_facts. rewrite !in_app_iff.
      right; right; right; right; right; left. apply in_flat_map.
      exists (b, i, t). split; [ exact Hp | right; left; reflexivity ].
    + destruct (s_has_usage (solution_of_tables T) t) eqn:Et;
        [ | reflexivity ].
      rewrite (has_usage_alias _ _ _ HS t s Et Hal) in Hs. discriminate Hs.
Qed.
