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

(* The proof of FlambdaReaperUnboxingRefinesWithin19Spec.v. Nothing here
   needs review: the parts that are tests are computed on each unit, the
   table [cannot_change] on each unit, and the tables of [inflate],
   closed, are a solution of the schedule
   (FlambdaReaperScheduleProofs.inflate_schedule). *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaBindersSpec FlambdaWellKindedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperLeast FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesOver2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesWithin13CcSpec
  FlambdaReaperUnboxingRefinesWithin16Spec FlambdaReaperScheduleSpec
  FlambdaReaperNoLeastSpec
  FlambdaReaperUnboxingRefinesWithin19Spec.
From OxCamlFlambda2 Require FlambdaReaperScheduleProofs.
Import ListNotations.

Module CE.
  Import ChangedExternalExample.
  Abbreviation facts := facts (only parsing).
  Abbreviation tables := tables (only parsing).
  Abbreviation unit_expr := unit_expr (only parsing).
  Abbreviation cannot_change := cannot_change (only parsing).
  Abbreviation unboxed := unboxed (only parsing).
  Abbreviation walk := walk (only parsing).
  Abbreviation reach_without_20 := reach_without_20 (only parsing).
  Abbreviation code20_changes := code20_changes (only parsing).
End CE.

Local Open Scope positive_scope.

(* The parts of the statement that are tests, each true. *)
Definition parts (ck : call_kind) : list bool :=
  [check_closed FlambdaReaperUnboxing.Examples.no_local (CE.facts ck)
     (CE.tables ck);
   CE.code20_changes ck;
   negb (mem_node (Node_variable 63) (t_any_source (CE.tables ck)));
   mem_pair (Node_variable 63) (Node_variable 63)
     (t_sources (CE.tables ck));
   alloc_has_code (CE.facts ck) (Node_variable 63) 20;
   flow_reach2 (CE.facts ck) (CE.tables ck) true 63 20;
   flow_reach2 (CE.facts ck) (CE.tables ck) false 63 20;
   negb
     (calls_unboxing_unit_flow3_ret_nr (fun _ => false)
        FlambdaReaperUnboxing.Examples.interface (CE.facts ck)
        (CE.tables ck) (CE.cannot_change ck)
        (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
           (CE.unit_expr ck))
        [] [] (CE.unit_expr ck));
   negb (CE.walk ck (flow_reach2 (CE.facts ck) (CE.tables ck)));
   CE.walk ck (CE.reach_without_20 ck);
   check_unboxed_uses (CE.facts ck) (CE.tables ck) (CE.unboxed ck);
   returns_values_to (unit_return FlambdaReaperUnboxing.Examples.interface)
     (CE.unit_expr ck)].

Lemma parts_ok :
  forallb (fun ck => forallb (fun b => b) (parts ck))
    ExternalCallExample.calls
  = true.
Proof. vm_cast_no_check (eq_refl true). Qed.

Lemma tables_eq (ck : call_kind) :
  CE.tables ck
  = inflate FlambdaReaperUnboxing.Examples.no_local (CE.facts ck) 200
      empty_tables.
Proof. unfold ChangedExternalExample.tables. reflexivity. Qed.

Lemma split12 (b1 b2 b3 b4 b5 b6 b7 b8 b9 b10 b11 b12 : bool) :
  forallb (fun b => b) [b1; b2; b3; b4; b5; b6; b7; b8; b9; b10; b11; b12]
  = true ->
  b1 = true ∧ b2 = true ∧ b3 = true ∧ b4 = true ∧ b5 = true ∧ b6 = true
  ∧ b7 = true ∧ b8 = true ∧ b9 = true ∧ b10 = true ∧ b11 = true
  ∧ b12 = true.
Proof.
  cbn [forallb]. rewrite andb_true_r. intros H.
  repeat (let H1 := fresh "H" in apply andb_true_iff in H as [H1 H]).
  repeat split; assumption.
Qed.

Theorem changed_external_reach : changed_external_reach_statement.
Proof.
  intros ck Hck. cbv zeta.
  assert (Hcc : CE.cannot_change ck = [Node_variable 63; Node_variable 63]).
  { destruct Hck as [<- | [<- | [<- | [<- | []]]]];
      vm_compute; reflexivity. }
  pose proof (proj1 (forallb_forall _ _) parts_ok ck Hck) as H.
  cbv beta in H. unfold parts in H.
  destruct (split12 _ _ _ _ _ _ _ _ _ _ _ _ H)
    as (H1 & H2 & H3 & H4 & H5 & H6 & H7 & H8 & H9 & H10 & H11 & H12).
  apply negb_true_iff in H3, H8, H9.
  assert (HS : schedule_solution FlambdaReaperUnboxing.Examples.no_local
                 (CE.facts ck) (CE.tables ck)).
  { rewrite tables_eq. apply FlambdaReaperScheduleProofs.inflate_schedule.
    rewrite <- tables_eq. exact H1. }
  refine (conj _ (conj Hcc (conj H2 (conj H3 (conj H4 (conj H5 (conj H6
            (conj H7 (conj H8 (conj H9 (conj H10 (conj H11 H12)))))))))))).
  exact HS.
Qed.
