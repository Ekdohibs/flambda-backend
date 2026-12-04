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

(* Why the units of [cc_trailing_param_example_statement] and
   [cc_leading_param_example_statement]
   (FlambdaReaperUnboxingRefinesWithin13CcSpec.v) fail
   [calls_unboxing_unit_flow3_nr], whatever the table [cannot_change].

   This file is to be reviewed: the units and the statement. The proof is
   in FlambdaReaperUnboxingRefinesWithin15CcProofs.v, which needs no
   review.

   The call of both units returns to the return continuation of the unit
   (a tail call of the unit). The check of the class
   ([calls_expr_f3] of FlambdaReaperUnboxingRefinesReach3Spec.v, which
   [calls_unboxing_unit_flow3_nr] runs from the top of the unit with no
   continuation described) asks the continuation of every call that may
   return to be a continuation bound in the unit, with a description of
   its parameters ([call_ok_f3]: [lookup (ap_continuation ap) C]); the
   return continuation of the unit is not one. The same units with the
   call returning to a handler bound in the unit, which returns its
   parameter to the return continuation of the unit, pass the check, with
   no code in [cannot_change] (where the code changes its calling
   convention: [derive_cannot_change] gives none) and with the code in it.
   The failure is a limit of the check, which leaves out every unit whose
   top level ends in a call that may return, and not something of the
   change of calling convention, nor of the compiler.
   - [cc_examples_return_continuation_statement]: the two units fail the
     check with [cannot_change] empty and with code 20 in it, and
     [derive_cannot_change] gives no code; the two units with the handler
     ([CcHandlerExamples]) pass it in both cases, and
     [derive_cannot_change] gives no code.
   - [cc_handler_refines_examples_statement]: the two units with the
     handler, with no code in [cannot_change], meet the premises of
     [cc_positions_flow3_refines_observably_statement] of
     FlambdaReaperUnboxingRefinesWithin15Spec.v (the map computed moves
     nothing for the deletion of the last parameter, and the position 0
     to 1 for the deletion of the first; the second fails
     [analysis_within_read] with its renaming and no position moved), so
     each refines its rebuilt unit up to observation. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaReaperGraphSpec
  FlambdaReaperTraversal FlambdaReaperSolution FlambdaReaperRebuild
  FlambdaReaperRebuildSpec FlambdaReaperCallingConventions
  FlambdaReaperUnboxing FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin13CcSpec
  FlambdaReaperUnboxingRefinesWithin14Spec
  FlambdaReaperUnboxingRefinesWithin15Spec.
Import ListNotations.

(* The units of [CcTrailingExample] and [CcLeadingExample] with the call
   returning to the handler 21, which returns its parameter [x34]. *)
Module CcHandlerExamples.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition call : apply_expr :=
  {| ap_callee := Var 13; ap_call_kind := Direct 20;
     ap_args := [Var 15; Var 16];
     ap_continuation := 21; ap_exn_continuation := 2;
     ap_exn_extra_args := [];
     ap_args_arity := [Singleton Value; Singleton Value];
     ap_return_arity := [Singleton Value] |}.

(* The unit with the code [c] bound to 20. *)
Definition unit_with (c : code) : expr :=
  Let_static [Bind_code 20 c]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let 16 Value (Prim (Variadic (Make_block (Block_kind_values 0))) [])
          (Let 15 Value
             (Prim (Variadic (Make_block (Block_kind_values 0))) [])
             (SettledExample.handler 21 34 (return_to 1 [Var 34])
                (Apply call))))).

Definition trailing : expr := unit_with CcTrailingExample.code20.

Definition leading : expr := unit_with CcLeadingExample.code20.

Definition facts (e : expr) : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface e.

Definition tables (e : expr) : FlambdaReaperGraphSpec.tables :=
  match compute_least no_local (facts e) 80 with
  | Some T => T
  | None => empty_tables
  end.

(* The first rebuilt unit, with no code in [cannot_change], and its
   facts. *)
Definition first (e : expr) : expr :=
  first_rebuild Auto interface e (tables e) [] true.

Definition facts1 (e : expr) : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface (first e).

(* Each made node from [m 7] to [m 18] to the next one: the first rebuilt
   unit prepares code 20 with one parameter node less. *)
Definition trailing_r : list (node * node) :=
  map (fun k => (Node_made k, Node_made (Pos.succ k)))
    [7; 8; 9; 10; 11; 12; 13; 14; 15; 16; 17; 18].

(* The same, and the parameter node [m 6] of the kept parameter [x32] to
   its node [m 7] in the unit. *)
Definition leading_r : list (node * node) :=
  (Node_made 6, Node_made 7) :: trailing_r.

(* The check with the code deps of the unit, no unboxing, and the table
   [cannot_change]. *)
Definition flow3 (e : expr) (cannot_change : list node) : bool :=
  calls_unboxing_unit_flow3_nr (fun _ => false) (facts e) (tables e)
    cannot_change (unit_code_deps Auto interface e) [] [] e.

End CcHandlerExamples.

Definition cc_examples_return_continuation_statement : Prop :=
  CcHandlerExamples.facts CcTrailingExample.unit_expr
  = CcTrailingExample.facts
  ∧ CcHandlerExamples.tables CcTrailingExample.unit_expr
    = CcTrailingExample.tables
  ∧ CcHandlerExamples.facts CcLeadingExample.unit_expr
    = CcLeadingExample.facts
  ∧ CcHandlerExamples.tables CcLeadingExample.unit_expr
    = CcLeadingExample.tables
  ∧ CcHandlerExamples.flow3 CcTrailingExample.unit_expr [] = false
  ∧ CcHandlerExamples.flow3 CcTrailingExample.unit_expr
      [Node_code_id 20%positive]
    = false
  ∧ derive_cannot_change CcTrailingExample.facts CcTrailingExample.tables
    = []
  ∧ CcHandlerExamples.flow3 CcLeadingExample.unit_expr [] = false
  ∧ CcHandlerExamples.flow3 CcLeadingExample.unit_expr
      [Node_code_id 20%positive]
    = false
  ∧ derive_cannot_change CcLeadingExample.facts CcLeadingExample.tables = []
  ∧ CcHandlerExamples.flow3 CcHandlerExamples.trailing [] = true
  ∧ CcHandlerExamples.flow3 CcHandlerExamples.trailing
      [Node_code_id 20%positive]
    = true
  ∧ derive_cannot_change
      (CcHandlerExamples.facts CcHandlerExamples.trailing)
      (CcHandlerExamples.tables CcHandlerExamples.trailing)
    = []
  ∧ CcHandlerExamples.flow3 CcHandlerExamples.leading [] = true
  ∧ CcHandlerExamples.flow3 CcHandlerExamples.leading
      [Node_code_id 20%positive]
    = true
  ∧ derive_cannot_change
      (CcHandlerExamples.facts CcHandlerExamples.leading)
      (CcHandlerExamples.tables CcHandlerExamples.leading)
    = [].

Definition cc_handler_refines_examples_statement : Prop :=
  least_solution (fun _ => false)
    (CcHandlerExamples.facts CcHandlerExamples.trailing)
    (CcHandlerExamples.tables CcHandlerExamples.trailing)
  ∧ analysis_within_read (fun _ => false) CcHandlerExamples.trailing_r
      (CcHandlerExamples.facts1 CcHandlerExamples.trailing)
      (CcHandlerExamples.facts CcHandlerExamples.trailing)
      (CcHandlerExamples.tables CcHandlerExamples.trailing)
    = true
  ∧ program_refines_observably CcHandlerExamples.trailing
      (rebuild_unit_unbox_fixed
         (CcHandlerExamples.facts CcHandlerExamples.trailing)
         (CcHandlerExamples.tables CcHandlerExamples.trailing) []
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
            CcHandlerExamples.trailing)
         [] [] true CcHandlerExamples.trailing)
  ∧ least_solution (fun _ => false)
      (CcHandlerExamples.facts CcHandlerExamples.leading)
      (CcHandlerExamples.tables CcHandlerExamples.leading)
  ∧ analysis_within_read (fun _ => false) CcHandlerExamples.leading_r
      (CcHandlerExamples.facts1 CcHandlerExamples.leading)
      (CcHandlerExamples.facts CcHandlerExamples.leading)
      (CcHandlerExamples.tables CcHandlerExamples.leading)
    = false
  ∧ analysis_within_read (fun _ => false) CcHandlerExamples.leading_r
      (move_positions
         (cc_position_map Auto FlambdaReaperUnboxing.Examples.interface
            CcHandlerExamples.leading
            (CcHandlerExamples.tables CcHandlerExamples.leading) [] true
            CcHandlerExamples.leading_r)
         (CcHandlerExamples.facts1 CcHandlerExamples.leading))
      (CcHandlerExamples.facts CcHandlerExamples.leading)
      (CcHandlerExamples.tables CcHandlerExamples.leading)
    = true
  ∧ program_refines_observably CcHandlerExamples.leading
      (rebuild_unit_unbox_fixed
         (CcHandlerExamples.facts CcHandlerExamples.leading)
         (CcHandlerExamples.tables CcHandlerExamples.leading) []
         (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface
            CcHandlerExamples.leading)
         [] [] true CcHandlerExamples.leading).
