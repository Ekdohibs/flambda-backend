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

(* The proofs of FlambdaReaperUnboxingRefinesWithin15CcSpec.v, computed,
   and, for the refinements, by
   [cc_positions_flow3_refines_observably] of
   FlambdaReaperUnboxingRefinesWithin15Proofs.v, whose premises are
   computed (the least tables by [check_least_sound], given to it rather
   than found by unification). Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaModel FlambdaReaperGraphSpec
  FlambdaReaperTraversal FlambdaReaperCallingConventions
  FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesWithin13CcSpec
  FlambdaReaperUnboxingRefinesWithin15CcSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxing FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesWithin15Proofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module LP.
  Import FlambdaReaperLeastProofs.
  Abbreviation check_least_sound := check_least_sound (only parsing).
End LP.
Module W15P.
  Import FlambdaReaperUnboxingRefinesWithin15Proofs.
  Abbreviation cc_positions_flow3_refines_observably :=
    cc_positions_flow3_refines_observably (only parsing).
End W15P.
Module UE.
  Import FlambdaReaperUnboxing.Examples.
  Abbreviation interface := interface (only parsing).
End UE.

Theorem cc_examples_return_continuation :
  cc_examples_return_continuation_statement.
Proof.
  unfold cc_examples_return_continuation_statement.
  repeat match goal with
         | |- _ ∧ _ => split; [ vm_compute; reflexivity | ]
         end.
  vm_compute; reflexivity.
Qed.

Theorem cc_handler_refines_examples :
  cc_handler_refines_examples_statement.
Proof.
  unfold cc_handler_refines_examples_statement.
  assert (HT : least_solution (fun _ => false)
                 (traverse_unit Auto UE.interface CcHandlerExamples.trailing)
                 (CcHandlerExamples.tables CcHandlerExamples.trailing))
    by (apply (LP.check_least_sound _ _ 100); vm_compute; reflexivity).
  assert (HL : least_solution (fun _ => false)
                 (traverse_unit Auto UE.interface CcHandlerExamples.leading)
                 (CcHandlerExamples.tables CcHandlerExamples.leading))
    by (apply (LP.check_least_sound _ _ 100); vm_compute; reflexivity).
  split; [ exact HT | ].
  split; [ vm_compute; reflexivity | ].
  split.
  { change (CcHandlerExamples.facts CcHandlerExamples.trailing)
      with (traverse_unit Auto UE.interface CcHandlerExamples.trailing).
    refine (W15P.cc_positions_flow3_refines_observably Auto (fun _ => false)
              UE.interface CcHandlerExamples.trailing
              (CcHandlerExamples.tables CcHandlerExamples.trailing) [] [] []
              true (fun _ => false) CcHandlerExamples.trailing_r
              _ _ _ _ _ _ _ _ _ _ _ _ _ HT _ _ _ _ _);
      [ intros f Hf'; discriminate Hf' | left; intros f; reflexivity
      | vm_compute; reflexivity .. ]. }
  split; [ exact HL | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  change (CcHandlerExamples.facts CcHandlerExamples.leading)
    with (traverse_unit Auto UE.interface CcHandlerExamples.leading).
  refine (W15P.cc_positions_flow3_refines_observably Auto (fun _ => false)
            UE.interface CcHandlerExamples.leading
            (CcHandlerExamples.tables CcHandlerExamples.leading) [] [] []
            true (fun _ => false) CcHandlerExamples.leading_r
            _ _ _ _ _ _ _ _ _ _ _ _ _ HL _ _ _ _ _);
    [ intros f Hf'; discriminate Hf' | left; intros f; reflexivity
    | vm_compute; reflexivity .. ].
Qed.
