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
(* [plain_reads] of FlambdaReaperUnboxingRefinesWithin12ReadsProofs.v for
   the tables of the compiler's schedule: its proof reads of least tables
   only that they are closed ([plain_reads_g]). Nothing here needs
   review. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs FlambdaReaperFlowSpec FlambdaReaperRebuild
  FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin11Spec
  FlambdaReaperUnboxingRefinesWithin12Spec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs FlambdaReaperLeastProofs
  FlambdaReaperCallingConventions
  FlambdaReaperIndirectDeadFramesTraversalProofs
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin10ShapeProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin11IsolatedProofs.
From OxCamlFlambda2 Require Import FlambdaReaperScheduleSpec
  FlambdaReaperUnboxingRefinesWithin12ReadsProofs.
Import ListNotations.

Theorem sched_plain_reads_nu (nu : node -> bool)
    (flag : reaper_preserve_direct_calls) (u : unit_interface)
    (e : expr) (T : tables) (pdc : bool) :
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e = true ->
  schedule_solution (fun _ => false) (traverse_unit flag u e) T ->
  unit_params_ok (pkn nu) e = true ->
  ∃ Dn : node -> Prop,
    (∀ w, Dn w ->
       (∀ fr, (w, fr) ∈ f_alias (traverse_unit flag u e) -> False)
       ∧ (∀ c fr, (c, w, fr) ∈ f_propagate (traverse_unit flag u e) ->
            s_has_usage (solution_of_tables T) c = false)
       ∧ (∀ c fr, (c, w, fr) ∈ f_alias_if_any_source (traverse_unit flag u e)
            -> False)
       ∧ (∀ i t, (w, i, t) ∈ f_parameter (traverse_unit flag u e) -> False)
       ∧ (∀ b i, (b, i, w) ∈ f_parameter (traverse_unit flag u e) -> False)
       ∧ (∀ f fr, (w, f, fr) ∈ f_constructor (traverse_unit flag u e) -> False)
       ∧ (∀ f b, (w, f, b) ∈ f_accessor (traverse_unit flag u e) -> Dn b))
    ∧ (∀ to_ f w, (to_, f, w) ∈ f_accessor (traverse_unit flag u e) ->
         is_return_field f = true ->
         s_has_usage (solution_of_tables T) to_ = true
         ∨ is_return_node (traverse_unit flag u e) to_ = true
         ∨ unread (traverse_unit flag u e) to_ = true ∨ Dn w
         ∨ nu to_ = true).
Proof.
  intros Hpu Hpr Hleast.
  exact (plain_reads_g nu flag u e T pdc Hpu Hpr
           (FlambdaReaperSolutionProofs.check_closed_sound _ _ _
              (proj2 Hleast))).
Qed.
