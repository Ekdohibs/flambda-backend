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

(* The usages of a unit at the calls that its run makes: the code of the
   closure that a callee holds, read off the usages of the callee, for
   every table closed under the rules.

   This file is to be reviewed: [usage_code_known] and the statements.
   The proofs are in FlambdaReaperUnboxingRefinesClosuresUsageRunProofs.v,
   which needs no review.

   FlambdaReaperUnboxingRefinesClosuresUsageSpec.v reads the code that may
   come to a callee off the usages, in place of the flow. The relation of
   the two rebuilds takes that code given [flow_run] of the run of the
   first rebuilt unit: at each call of [f], the code of the closure that
   [f] holds is in the code read for [f]. The flow gives it at a callee
   with any source only by bringing every code there; the usages give it
   at every callee:
   - [run_callee_used_statement]: at each call of a variable [f] that the
     run of a unit of the heap fragment makes, for tables closed for its
     facts, [f] has a usage, and [usages f f] or any usage. The facts of
     the call give it: the call reads a call witness off [f], and the
     code id off it (through an alias, in code that is used) into a node
     with any usage.
   - [run_closure_usage_statement]: at each such call, the code of the
     closure that [f] holds is in [usage_code_known] of [f]: the closure
     is at an allocation that [may_come_from] [f]
     (FlambdaReaperFlowSpec.flows), so that it has [f] among its usages,
     or any usage, and the witness of known arity of the allocation names
     the code, or has any source (the witness of a closure of code that
     the unit does not bind).
   - [run_partial_usage_statement]: at each such call, where [f] holds a
     partial application, the code of its closure is in
     FlambdaReaperUnboxingRefinesClosuresUsageSpec.usage_code of [f] at
     unknown arity: the last call that gave the partial application its
     arguments returns an allocation whose witness of unknown arity names
     the code (the chain of the witnesses of the code, as
     FlambdaReaperUnboxingRefinesReach2Proofs.partial_reach has it for
     the flow), and that allocation may come to [f].
   That is what [flow_run] asks of the code read for a callee; the code
   that what is left of an over-application calls ([rem]) is read off the
   flow (FlambdaReaperFlowProofs.step_rem_used gives it of the flow only:
   [rem_used], the sources of the first result of a witness of code).

   [usage_code_known] counts the witnesses with any source, which
   FlambdaReaperUnboxingRefinesClosuresUsageSpec.usage_code and
   FlambdaReaperUnboxingRefinesClosuresPairedSpec.upx_usage_link do not:
   the witness of a closure of code that the unit does not bind stands
   for any code. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperLocalFields.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesClosuresUsageSpec.
Import ListNotations.

(* The code [id] named by the call witness of known arity of an
   allocation that has [n] among its usages in [T], or has any usage in
   [T]; or any code, where that witness has any source in [T]. *)
Definition usage_code_known (F : facts) (T : tables) (n : node)
    (id : code_id) : bool :=
  existsb
    (fun '(x, relation, w) =>
       field_eqb relation (Field_call_witness Known_arity_code_pointer)
       && (mem_pair x n (t_usages T) || mem_node x (t_any_usage T))
       && (mem_node w (t_any_source T)
           || existsb
                (fun '(w', relation', c) =>
                   node_eqb w' w
                   && field_eqb relation' Field_code_id_of_call_witness
                   && node_eqb c (Node_code_id id))
                (f_constructor F)))
    (f_constructor F).

Definition run_callee_used_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (n : nat) (s : state)
    (ap : apply_expr) (f : variable),
    is_local_slots_only is_local ->
    in_heap_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
    state_expr s = Apply ap ->
    ap_callee ap = Var f ->
    mem_node (Node_variable f) (t_has_usage T) = true
    ∧ (mem_pair (Node_variable f) (Node_variable f) (t_usages T) = true
       ∨ mem_node (Node_variable f) (t_any_usage T) = true).

Definition run_closure_usage_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (n : nat) (s : state)
    (ap : apply_expr) (f : variable) (v : value) (id : code_id)
    (slots : list (value_slot * value)),
    is_local_slots_only is_local ->
    in_heap_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
    state_expr s = Apply ap ->
    ap_callee ap = Var f ->
    lookup f (state_vars s) = Some v ->
    closure_of (state_statics s) v = Some (id, slots) ->
    usage_code_known (traverse_unit flag u e) T (Node_variable f) id = true.

Definition run_partial_usage_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (n : nat) (s : state)
    (ap : apply_expr) (f : variable) (cl : value) (applied : list value)
    (aa : arity) (id : code_id) (slots : list (value_slot * value)),
    is_local_slots_only is_local ->
    in_heap_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
    state_expr s = Apply ap ->
    ap_callee ap = Var f ->
    lookup f (state_vars s)
    = Some (Value_partial_application cl applied aa) ->
    closure_of (state_statics s) cl = Some (id, slots) ->
    FlambdaReaperUnboxingRefinesClosuresUsageSpec.usage_code
      (traverse_unit flag u e) T false (Node_variable f) id
    = true.
