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

(* [plain_unit_reads_rest] of FlambdaReaperUnboxingRefinesWithin9Proofs.v
   for the tables of the compiler's schedule. Nothing here needs review.

   The proof reads two things of least tables: that they are closed, and
   that they pass [check_field_used_exact], which the tables of the
   schedule pass (FlambdaReaperScheduleProofs.schedule_field_used_exact).
   It is that of FlambdaReaperUnboxingRefinesWithin9Proofs.v with these. *)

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
  FlambdaReaperUnboxingRefinesWithin9PoisonProofs
  FlambdaReaperUnboxingRefinesWithin9Proofs FlambdaReaperScheduleProofs.
From OxCamlFlambda2 Require Import FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin5SimProofs FlambdaReaperScheduleSpec.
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

(* ======================================================================== *)
(* The reads of the rest                                                    *)
(* ======================================================================== *)

Theorem sched_plain_unit_reads_rest (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (pdc : bool) :
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  FlambdaReaperUnboxingRefinesWithin9Proofs.reads_rest (fun _ => false)
    (traverse_unit flag u e) T
  = true.
Proof.
  intros Hpu Hpr HL.
  set (F := traverse_unit flag u e) in *.
  set (S := solution_of_tables T) in *.
  set (syms := static_names symbols_of_binding e).
  set (A := unit_end syms (traverse (unit_env flag u e) e start_acc)).
  assert (HF : F = facts_of_list (acc_facts A))
    by exact (traverse_unit_eq flag u e).
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound _ F T
                (proj2 HL))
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
  rewrite HF in HL |- *.
  pose proof (FlambdaReaperSolutionProofs.check_field_used_exact_sound _ _ T
                (FlambdaReaperScheduleProofs.schedule_field_used_exact _ _ T
                   HL))
    as HE.
  unfold S in *. clear S.
  unfold FlambdaReaperUnboxingRefinesWithin9Proofs.reads_rest. cbv zeta.
  repeat (apply andb_true_iff; split).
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
