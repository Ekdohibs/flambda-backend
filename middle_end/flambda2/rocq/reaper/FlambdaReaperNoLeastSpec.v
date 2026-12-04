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

(* Units on which the reaper's rules have no least solution: a closure
   of code that the unit does not bind, called.

   This file is to be reviewed: the statements and the examples. The
   check is FlambdaReaperNoLeast.v, which needs no review; the proofs
   are FlambdaReaperNoLeastProofs.v.

   The check. [check_no_least m] tests that no tables are a least
   solution (FlambdaReaperLeastSpec.least_solution) by a case on
   [any_usage m] ([check_no_least_sound_statement]); FlambdaReaperNoLeast.v
   says how.

   The loop. Where the unit does not bind the code [id] of a closure
   [x] (code of another unit, which a closure has after inlining a
   function of that unit that returns one), the traversal gives [x] one
   call witness [w] for both arities, with any source, whose field of the
   code id holds [x] itself ([add_closure_dep], case of no code dep; the
   compiler does the same: middle_end/flambda2/reaper/traverse_acc.ml,
   [add_closure_dep], where a closure of code that has no code dep gets
   the variable [external_code_id_witness] with [add_any_source] in both
   its call witness fields, and the witness gets the closure in its field
   [code_id_of_call_witness]). A call of [x] reads a call witness off
   [x] into a node [r], and the code id off [r] (through an alias) into
   a node with any usage. Where [w] has no any usage and [x] no any
   source, the rules derive an alias of [r] to [w] (the read off [x],
   whose source is [x]), a usage of [w] by the node whose code id is read
   ([nontop_usages]), so an alias of the reader of the code id to [x]
   (the field of the code id of [w]), so any usage of [x], and of [w], a
   field of [x]. Where [w] has any usage, these rules do not fire, and
   nothing else gives [w] any usage. So [any_usage w] is derived exactly
   where its guard [~~(any_usage w)] holds, and no tables are a
   least solution.

   The examples. [ExternalCallExample]: the closure [x63] of code 99,
   which the unit does not bind, called with 1, at unknown arity, at
   known arity, or directly; no least solution
   ([external_call_no_least_statement]). It is the smallest such unit:
   the unit that returns the closure has one
   ([returned_closure_least_statement]), and so has the unit that binds
   code 99 and makes the call at unknown arity
   ([resolved_call_least_statement]). Simplify gives such a unit when it
   inlines a function of another unit that returns a closure, and calls
   the closure: directly where it knows its code, at unknown or known
   arity where it does not, as after joining two such closures
   ([external_join_no_least_statement]). The tables of the compiler's
   schedule (FlambdaReaperLeast.inflate, the guards read off the tables
   so far) are closed there, and have [any_usage] of [w] and of [x63]
   and a usage of [w], a tuple that no least solution has with any usage
   (FlambdaReaperLeastSpec.least_no_stale_statement)
   ([external_call_inflate_statement]): the closure and its witness
   escape, as the comment of the compiler's [add_closure_dep] has it
   (such a closure must make the whole block escape). The unit
   FlambdaReaperUnboxingRefinesClosuresPairedSpec.ExternalClosureExample
   has no least solution either ([external_closure_no_least_statement]);
   its tables, those of the schedule, are of the same shape
   ([external_closure_inflate_statement]).

   So the statements that take a least solution of the rules on the
   facts of the unit, or of its first rebuilt unit where it keeps the
   call, say nothing of such units: their premise holds of no tables.
   Those that take tables closed under the rules hold of the tables of
   the schedule. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperUnboxing FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperNoLeast.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesClosuresPairedSpec.
Import ListNotations.

(* ======================================================================== *)
(* The check                                                                *)
(* ======================================================================== *)

Definition check_no_least_sound_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (m : node) (fuel : nat),
    check_no_least is_local F m fuel = true ->
    ∀ T : tables, ~ least_solution is_local F T.

(* ======================================================================== *)
(* A closure of code that the unit does not bind, called                    *)
(* ======================================================================== *)

(* The unit binds [x63] to a closure of code 99, which it does not bind,
   and calls it with 1, with the call kind [ck]. *)
Module ExternalCallExample.

Import FlambdaReaperUnboxing.Examples.
Local Open Scope positive_scope.

Definition call_63 (ck : call_kind) : apply_expr :=
  {| ap_callee := Var 63; ap_call_kind := ck; ap_args := [int 1];
     ap_continuation := 1; ap_exn_continuation := 2;
     ap_exn_extra_args := []; ap_args_arity := [Singleton Value];
     ap_return_arity := [Singleton Value] |}.

Definition unit_expr (ck : call_kind) : expr :=
  Let 63 Value (Closure_of_set 73 [(73, 99)] []) (Apply (call_63 ck)).

(* The call kinds: unknown arity, known arity, direct. *)
Definition calls : list call_kind :=
  [Indirect_unknown_arity; Indirect_known_arity None;
   Indirect_known_arity (Some [99]); Direct 99].

Definition facts (ck : call_kind) : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface (unit_expr ck).

(* The tables of the compiler's schedule. *)
Definition tables (ck : call_kind) : FlambdaReaperGraphSpec.tables :=
  inflate no_local (facts ck) 200 empty_tables.

(* The call witness of [x63], which the traversal makes after the nodes
   of the call. *)
Definition witness (ck : call_kind) : node :=
  match ck with
  | Direct _ => Node_made 8
  | _ => Node_made 6
  end.

(* The unit with code 99, which returns its parameter, bound. *)
Definition resolved_expr : expr :=
  Let_static
    [Bind_code 99
       (Code [40] 41 3 4
          (make_code_metadata [Singleton Value] [Singleton Value])
          (return_to 3 [Var 40]))]
    (unit_expr Indirect_unknown_arity).

Definition resolved_facts : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface resolved_expr.

(* The unit that returns the closure, with no call. *)
Definition returned_expr : expr :=
  Let 63 Value (Closure_of_set 73 [(73, 99)] []) (return_to 1 [Var 63]).

Definition returned_facts : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface returned_expr.

(* The closures [x61] of code 98 and [x63] of code 99, neither of which
   the unit binds, joined at the parameter [x21] of the handler 20 by a
   switch on an opaque 0, and [x21] called with 1, with the call kind
   [ck]. *)
Definition join_expr (ck : call_kind) : expr :=
  Let 61 Value (Closure_of_set 71 [(71, 98)] [])
    (Let 63 Value (Closure_of_set 73 [(73, 99)] [])
       (Let 5 Value (Prim (Unary (Opaque_identity Value)) [int 0])
          (Let_cont_non_recursive 20
             (Handler [21] (make_handler_metadata [Value])
                (Apply
                   {| ap_callee := Var 21; ap_call_kind := ck;
                      ap_args := [int 1]; ap_continuation := 1;
                      ap_exn_continuation := 2; ap_exn_extra_args := [];
                      ap_args_arity := [Singleton Value];
                      ap_return_arity := [Singleton Value] |}))
             (Switch (Var 5)
                [(0%Z,
                  {| ac_continuation := 20; ac_args := [Var 61];
                     ac_trap_action := None |});
                 (1%Z,
                  {| ac_continuation := 20; ac_args := [Var 63];
                     ac_trap_action := None |})])))).

Definition join_facts (ck : call_kind) : FlambdaReaperGraphSpec.facts :=
  traverse_unit Auto interface (join_expr ck).

End ExternalCallExample.

(* Whatever the kind of the call, the rules have no least solution on
   the unit. *)
Definition external_call_no_least_statement : Prop :=
  ∀ ck : call_kind,
    ck ∈ ExternalCallExample.calls ->
    ∀ T : tables,
      ~ least_solution FlambdaReaperUnboxing.Examples.no_local
          (ExternalCallExample.facts ck) T.

(* The tables of the compiler's schedule on the unit are closed, and
   have any usage of the witness [w] and of the closure, and a usage of
   [w]. *)
Definition external_call_inflate_statement : Prop :=
  ∀ ck : call_kind,
    ck ∈ ExternalCallExample.calls ->
    let F := ExternalCallExample.facts ck in
    let T := ExternalCallExample.tables ck in
    let w := ExternalCallExample.witness ck in
    check_closed FlambdaReaperUnboxing.Examples.no_local F T = true
    ∧ mem_node w (t_any_usage T) = true
    ∧ mem_node (Node_variable 63%positive) (t_any_usage T) = true
    ∧ existsb (fun p => node_eqb w (fst p)) (t_usages T) = true.

(* Nor on the join of two such closures, called at unknown or at known
   arity. *)
Definition external_join_no_least_statement : Prop :=
  ∀ ck : call_kind,
    ck ∈ [Indirect_unknown_arity; Indirect_known_arity None] ->
    ∀ T : tables,
      ~ least_solution FlambdaReaperUnboxing.Examples.no_local
          (ExternalCallExample.join_facts ck) T.

(* With code 99 bound, the rules have a least solution on the unit. *)
Definition resolved_call_least_statement : Prop :=
  ∃ T : tables,
    least_solution FlambdaReaperUnboxing.Examples.no_local
      ExternalCallExample.resolved_facts T.

(* With no call, the rules have a least solution on the unit. *)
Definition returned_closure_least_statement : Prop :=
  ∃ T : tables,
    least_solution FlambdaReaperUnboxing.Examples.no_local
      ExternalCallExample.returned_facts T.

(* The rules have no least solution on
   FlambdaReaperUnboxingRefinesClosuresPairedSpec.ExternalClosureExample,
   whose closure [x63] of code 99 has the witness [m17]. *)
Definition external_closure_no_least_statement : Prop :=
  ∀ T : tables,
    ~ least_solution FlambdaReaperUnboxing.Examples.no_local
        FlambdaReaperUnboxingRefinesClosuresPairedSpec
        .ExternalClosureExample.facts
        T.

(* The tables of the compiler's schedule on that unit, those of its
   statements, are closed, and have any usage of [m17] and of [x63], and
   a usage of [m17]. *)
Definition external_closure_inflate_statement : Prop :=
  let F :=
    FlambdaReaperUnboxingRefinesClosuresPairedSpec.ExternalClosureExample
    .facts in
  let T :=
    FlambdaReaperUnboxingRefinesClosuresPairedSpec.ExternalClosureExample
    .tables in
  let w := Node_made 17%positive in
  check_closed FlambdaReaperUnboxing.Examples.no_local F T = true
  ∧ mem_node w (t_any_usage T) = true
  ∧ mem_node (Node_variable 63%positive) (t_any_usage T) = true
  ∧ existsb (fun p => node_eqb w (fst p)) (t_usages T) = true.
