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
(* A unit on which the rules have no least solution, an instance of the
   statements of the plain class for the tables of the compiler's schedule
   (FlambdaReaperUnboxingRefinesWithin18PlainSpec.v); and tables of the
   schedule with a source of a node with any source, which no least
   solution has.

   This file is to be reviewed: the example and the statement. The proof
   is in FlambdaReaperUnboxingRefinesWithin18ExamplesProofs.v, which needs
   no review.

   - [sched_plain_external_example_statement] ([PlainExternalExample]): a
     unit that binds code 20 (one parameter, returned) to the closure
     [x13], calls it directly, and passes its result to a call of the
     closure [x63] of code 99, which the unit does not bind (with each of
     the four call kinds of FlambdaReaperNoLeastSpec.ExternalCallExample),
     each call returning to a handler. The rules have no least solution
     on it (FlambdaReaperNoLeast.check_no_least with the call witness of
     [x63]); with the tables of [inflate] (closed, so a solution of the
     schedule), code 20 and the table [cannot_change] derived from them,
     it meets every premise of
     [sched_plain_flow3_refines_observably_statement], so refines its
     rebuilt unit up to observation.
   - [sched_stale_source_statement]: on the units of
     FlambdaReaperNoLeastSpec.ExternalCallExample, the tables of [inflate]
     (a solution of the schedule) have the call witness of [x63] among its
     own sources while it has any source: the rule [nontop_sources]
     concluded the source at a stage where the witness had no any source,
     and the tuple stays. A least solution has no such tuple
     (FlambdaReaperLeastSpec.least_no_stale_statement), and the proofs of
     the statements of the class with the map computed read that it has
     none (FlambdaReaperUnboxingRefinesWithin15Proofs.sources_no_any_source);
     FlambdaReaperUnboxingRefinesWithin18Spec.v says why the conclusion
     holds for the tables of the schedule all the same. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaWellKindedSpec
  FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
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
  FlambdaReaperNoLeastSpec FlambdaReaperUnboxingRefinesWithin18PlainSpec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec.
Import ListNotations.

(* ======================================================================== *)
(* A unit with no least solution                                            *)
(* ======================================================================== *)

(* Code 20 returns its one parameter; [x13] is a closure of it, called
   directly with the block [x15], returning to the handler 21, which calls
   the closure [x63] of code 99, not bound, with its parameter [x22], with
   the call kind [ck], returning to the handler 23, which returns its
   parameter. *)
Module PlainExternalExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition code20 : code :=
  Code [30] 31 6 7
    (make_code_metadata [Singleton Value] [Singleton Value])
    (return_to 6 [Var 30]).

Definition call_13 : apply_expr :=
  {| ap_callee := Var 13; ap_call_kind := Direct 20; ap_args := [Var 15];
     ap_continuation := 21; ap_exn_continuation := 2;
     ap_exn_extra_args := []; ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition call_63 (ck : call_kind) : apply_expr :=
  {| ap_callee := Var 63; ap_call_kind := ck; ap_args := [Var 22];
     ap_continuation := 23; ap_exn_continuation := 2;
     ap_exn_extra_args := []; ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition unit_expr (ck : call_kind) : expr :=
  Let_static [Bind_code 20 code20]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let 63 Value (Closure_of_set 73 [(73, 99)] [])
          (Let 15 Value
             (Prim (Variadic (Make_block (Block_kind_values 0))) [])
             (Let_cont_non_recursive 21
                (Handler [22] (make_handler_metadata [Value])
                   (Let_cont_non_recursive 23
                      (Handler [24] (make_handler_metadata [Value])
                         (return_to 1 [Var 24]))
                      (Apply (call_63 ck))))
                (Apply call_13))))).

(* The call witness of [x63], which the traversal makes after the nodes
   of code 20 and of the call of [x13]. *)
Definition witness (ck : call_kind) : node :=
  match ck with
  | Direct _ => Node_made 19
  | _ => Node_made 17
  end.

End PlainExternalExample.

Definition sched_plain_external_example_statement : Prop :=
  ∀ ck : call_kind,
    ck ∈ ExternalCallExample.calls ->
    let e := PlainExternalExample.unit_expr ck in
    let F := traverse_unit Auto FlambdaReaperUnboxing.Examples.interface e in
    let T :=
      inflate FlambdaReaperUnboxing.Examples.no_local F 200 empty_tables in
    (∀ T' : tables,
       ~ least_solution FlambdaReaperUnboxing.Examples.no_local F T')
    ∧ program_refines_observably e
        (rebuild_unit_unbox_fixed F T
           (Node_code_id 20%positive :: derive_cannot_change F T)
           (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface e)
           [] [] true e).

(* ======================================================================== *)
(* A stale source                                                           *)
(* ======================================================================== *)

Definition sched_stale_source_statement : Prop :=
  ∀ ck : call_kind,
    ck ∈ ExternalCallExample.calls ->
    let F := ExternalCallExample.facts ck in
    let T := ExternalCallExample.tables ck in
    let w := ExternalCallExample.witness ck in
    schedule_solution FlambdaReaperUnboxing.Examples.no_local F T
    ∧ s_sources (solution_of_tables T) w w = true
    ∧ s_any_source (solution_of_tables T) w = true.
