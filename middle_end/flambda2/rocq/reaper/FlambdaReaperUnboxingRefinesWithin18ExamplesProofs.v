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
(* The proof of FlambdaReaperUnboxingRefinesWithin18ExamplesSpec.v.
   Nothing here needs review: for each unit, the premises that are tests
   are computed, as is the check of FlambdaReaperNoLeast.v, and the tables
   of [inflate], closed, are a solution of the schedule
   (FlambdaReaperScheduleProofs.inflate_schedule). The statement is applied
   to each unit with its terms given, the tests left to [vm_compute]: a
   first version, which split one test of all the premises and passed the
   parts to the statement, spent minutes in the kernel at [Qed]. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaWellKindedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperLeast FlambdaReaperLeastSpec FlambdaReaperLocalFields
  FlambdaReaperLocalFieldsSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesReach2Spec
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
  FlambdaReaperUnboxingRefinesWithin11Spec FlambdaReaperScheduleSpec
  FlambdaReaperNoLeast FlambdaReaperNoLeastSpec
  FlambdaReaperUnboxingRefinesWithin18PlainSpec
  FlambdaReaperUnboxingRefinesWithin18ExamplesSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesWithin5Proofs
  FlambdaReaperUnboxingRefinesWithin9Proofs
  FlambdaReaperUnboxingRefinesWithin18ValuedProofs
  FlambdaReaperUnboxingRefinesWithin18ReturnsProofs
  FlambdaReaperUnboxingRefinesWithin18PlainProofs
  FlambdaReaperNoLeastProofs FlambdaReaperScheduleProofs FlambdaMapProofs.
Import ListNotations.

(* ======================================================================== *)
(* A unit with no least solution                                            *)
(* ======================================================================== *)

Module X.
  Import FlambdaReaperUnboxing.Examples.
  Abbreviation no_local := no_local (only parsing).
  Abbreviation interface := interface (only parsing).
End X.

(* The code ids of the unit in a table, as a test. *)
Lemma ids_in (e : expr) (cc : list node) :
  forallb (fun id => mem_node (Node_code_id id) cc)
    (static_names code_ids_bound e)
  = true ->
  ∀ id : code_id,
    among id (static_names code_ids_bound e) = true ->
    mem_node (Node_code_id id) cc = true.
Proof.
  intros H id Hid. rewrite forallb_forall in H.
  exact (H id (proj1 (FlambdaMapProofs.among_In _ _) Hid)).
Qed.

(* A premise of the statement on a computed unit: the tables of [inflate]
   are a solution of the schedule where they are closed; the code ids are
   in the table as a test; the other premises are tests. *)
Ltac pext_goal :=
  lazymatch goal with
  | |- schedule_solution _ _ _ =>
    apply FlambdaReaperScheduleProofs.inflate_schedule; vm_compute;
    reflexivity
  | |- ∀ id : code_id, _ => apply ids_in; vm_compute; reflexivity
  | |- _ = true => vm_compute; reflexivity
  end.

Ltac pext_case :=
  match goal with
  | |- (∀ T' : tables, ~ least_solution _ ?F T')
       ∧ program_refines_observably (PlainExternalExample.unit_expr ?ck)
           (rebuild_unit_unbox_fixed _ ?T ?cc _ _ _ _ _) =>
    split;
    [ apply (FlambdaReaperNoLeastProofs.check_no_least_sound _ _
               (PlainExternalExample.witness ck) 200);
      vm_compute; reflexivity
    | refine (FlambdaReaperUnboxingRefinesWithin18PlainProofs
              .sched_plain_flow3_refines_observably Auto X.interface
                (PlainExternalExample.unit_expr ck) T cc
                [] [] true (fun _ => false) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
                _);
      pext_goal ]
  end.

Theorem sched_plain_external_example :
  sched_plain_external_example_statement.
Proof.
  intros ck Hck. cbv zeta.
  destruct Hck as [<- | [<- | [<- | [<- | []]]]]; pext_case.
Qed.

(* ======================================================================== *)
(* A stale source                                                           *)
(* ======================================================================== *)

Theorem sched_stale_source : sched_stale_source_statement.
Proof.
  intros ck Hck. cbv zeta.
  destruct Hck as [<- | [<- | [<- | [<- | []]]]];
    (split;
     [ apply FlambdaReaperScheduleProofs.inflate_schedule; vm_compute;
       reflexivity
     | split; vm_compute; reflexivity ]).
Qed.

