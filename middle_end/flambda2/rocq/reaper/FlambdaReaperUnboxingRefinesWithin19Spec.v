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

(* Why a unit that both changes the calling convention of its code and
   calls a closure of code that it does not bind fails the class check
   [calls_unboxing_unit_flow3_ret_nr]
   (FlambdaReaperUnboxingRefinesWithin16Spec.v).

   This file is to be reviewed: the example and the statement. The proof
   is in FlambdaReaperUnboxingRefinesWithin19Proofs.v, which needs no
   review.

   The check walks the unit with [calls_expr_f3]
   (FlambdaReaperUnboxingRefinesReach3Spec.v). At a call of a closure
   whose code it does not know ([ind_call_ok_f3]), it asks every code of
   the unit that the flow may bring to the callee ([flow_reach2]) to keep
   its calling convention ([ind_code_ok_o1] asks [Not_changing_u]). The
   flow ([flow_reach] of FlambdaReaperUnboxingRefinesReachSpec.v) brings
   to a variable the code of each allocation among its sources that
   [alloc_has_code] names, and [alloc_has_code] takes an allocation whose
   witness of known arity has any source as one "which may be of any
   code". The traversal gives any source to such a witness for a closure
   of code that the unit does not bind: [add_closure_dep] of
   FlambdaReaperTraversal.v ([Traverse_acc.add_closure_dep]), in the
   branch for a code id with no code dep, makes a fresh witness with any
   source. So at the call of such a closure, the check asks every code of
   the unit to keep its calling convention, and a unit whose code changes
   its calling convention fails it.

   This is a limit of the check, not of what the compiler does. The
   compiler does not keep every calling convention there: the table
   [cannot_change] that it derives ([derive_cannot_change]) holds the
   closure only, and the code of the unit changes its calling convention.
   Nor could the run bring the code of the unit to the callee: the
   closure is one of code that the unit does not bind, and its only
   source is its own allocation. In the proof of the flow
   (FlambdaReaperUnboxingRefinesReachProofs.alloc_reach), the disjunct of
   any source is read only for code with no code dep in the run
   ([called_by]); a variant of [alloc_has_code] that reads it only for
   code that the unit does not bind would let the example pass (the walk
   passes with the code of the unit taken out of the flow of the call),
   but each statement of the class names [calls_unboxing_unit_flow3_ret_nr]
   with [flow_reach2], so the variant would be proved through every layer
   of the class.

   - [ChangedExternalExample]: code 20 of parameters [x30] and [x32],
     returning [x30], bound to [x13] and called directly with [x15] and
     [x16], returning to the handler 21, which passes its parameter [x22]
     to a call of the closure [x63] of code 99, which the unit does not
     bind, with the call kind [ck], returning to the return continuation
     of the unit.
   - [changed_external_reach_statement]: for each of the four call kinds
     of FlambdaReaperNoLeastSpec.ExternalCallExample, with the tables of
     [inflate] (a solution of the schedule) and the table [cannot_change]
     derived from them ([x63] twice, so not code 20): code 20 changes its
     calling convention (its last parameter is deleted); [x63] has no any
     source, its allocation is a source of it and names code 20 by
     [alloc_has_code], so the flow brings code 20 to [x63] for calls of
     known arity and not; the check fails, and its walk fails; the same
     walk with code 20 taken out of the flow passes, and so do the other
     two parts of the check. *)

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
  FlambdaReaperNoLeastSpec.
Import ListNotations.

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

Module ChangedExternalExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

(* The call of the closure [x63] with [x22], of the call kind [ck],
   returning to [k]. *)
Definition call_63 (ck : call_kind) (k : continuation) : apply_expr :=
  {| ap_callee := Var 63; ap_call_kind := ck; ap_args := [Var 22];
     ap_continuation := k; ap_exn_continuation := 2;
     ap_exn_extra_args := []; ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

(* The direct call of code 20, returning to [k]. *)
Definition call_13 (k : continuation) : apply_expr :=
  {| ap_callee := Var 13; ap_call_kind := Direct 20;
     ap_args := [Var 15; Var 16];
     ap_continuation := k; ap_exn_continuation := 2;
     ap_exn_extra_args := [];
     ap_args_arity := [Singleton Value; Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition unit_expr (ck : call_kind) : expr :=
  Let_static [Bind_code 20 CcTrailingExample.code20]
    (Let 13 Value (Closure_of_set 40 [(40, 20)] [])
       (Let 63 Value (Closure_of_set 73 [(73, 99)] [])
          (Let 16 Value
             (Prim (Variadic (Make_block (Block_kind_values 0))) [])
             (Let 15 Value
                (Prim (Variadic (Make_block (Block_kind_values 0))) [])
                (Let_cont_non_recursive 21
                   (Handler [22] (make_handler_metadata [Value])
                      (Apply (call_63 ck 1)))
                   (Apply (call_13 21))))))).

Definition facts (ck : call_kind) : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface (unit_expr ck).

(* The tables of the compiler's schedule. *)
Definition tables (ck : call_kind) : FlambdaReaperGraphSpec.tables :=
  inflate no_local (facts ck) 200 empty_tables.

Definition cannot_change (ck : call_kind) : list node :=
  derive_cannot_change (facts ck) (tables ck).

Definition unboxed (ck : call_kind) : list (node * unboxed_fields) :=
  fst (unit_unboxed_fields (facts ck) (tables ck) [] [] (unit_expr ck)).

(* The walk of [calls_unboxing_unit_flow3_ret_nr], with the flow
   [reach]. *)
Definition walk (ck : call_kind) (reach : bool -> variable -> code_id -> bool)
    : bool :=
  calls_expr_f3 (facts ck) (solution_of_tables (tables ck))
    (fun n => mem_node n (cannot_change ck))
    (unit_code_deps Auto interface (unit_expr ck))
    (static_names code_ids_bound (unit_expr ck))
    (bound_code_metadata (unit_expr ck)) (unboxed ck) (fun _ => false)
    reach (over_reach (facts ck) (tables ck))
    (rem_reach (facts ck) (tables ck)) []
    [(unit_return interface, (exn_pdescs, true))] (unit_expr ck).

(* The flow of the check, with code 20 taken out. *)
Definition reach_without_20 (ck : call_kind) (known : bool) (f : variable)
    (id : code_id) : bool :=
  flow_reach2 (facts ck) (tables ck) known f id && negb (Pos.eqb id 20).

(* Code 20 changes its calling convention. *)
Definition code20_changes (ck : call_kind) : bool :=
  match lookup 20 (bound_code_metadata (unit_expr ck)) with
  | Some metadata =>
    match
      code_change_u (solution_of_tables (tables ck))
        (fun n => mem_node n (cannot_change ck))
        (unit_code_deps Auto interface (unit_expr ck))
        (static_names code_ids_bound (unit_expr ck)) (unboxed ck) 20
        metadata
    with
    | Changing_u _ _ => true
    | Not_changing_u => false
    end
  | None => false
  end.

End ChangedExternalExample.

Local Open Scope positive_scope.

(* ======================================================================== *)
(* The statement                                                            *)
(* ======================================================================== *)

Definition changed_external_reach_statement : Prop :=
  ∀ ck : call_kind,
    ck ∈ ExternalCallExample.calls ->
    let F := ChangedExternalExample.facts ck in
    let T := ChangedExternalExample.tables ck in
    let e := ChangedExternalExample.unit_expr ck in
    schedule_solution (fun _ => false) F T
    ∧ ChangedExternalExample.cannot_change ck
      = [Node_variable 63; Node_variable 63]
    ∧ ChangedExternalExample.code20_changes ck = true
    ∧ mem_node (Node_variable 63) (t_any_source T) = false
    ∧ mem_pair (Node_variable 63) (Node_variable 63) (t_sources T) = true
    ∧ alloc_has_code F (Node_variable 63) 20 = true
    ∧ flow_reach2 F T true 63 20 = true
    ∧ flow_reach2 F T false 63 20 = true
    ∧ calls_unboxing_unit_flow3_ret_nr (fun _ => false)
        FlambdaReaperUnboxing.Examples.interface F T
        (ChangedExternalExample.cannot_change ck)
        (unit_code_deps Auto FlambdaReaperUnboxing.Examples.interface e)
        [] [] e
      = false
    ∧ ChangedExternalExample.walk ck (flow_reach2 F T) = false
    ∧ ChangedExternalExample.walk ck
        (ChangedExternalExample.reach_without_20 ck)
      = true
    ∧ check_unboxed_uses F T (ChangedExternalExample.unboxed ck) = true
    ∧ returns_values_to
        (unit_return FlambdaReaperUnboxing.Examples.interface) e
      = true.
