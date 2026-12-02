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

(* The result types of code at the returns of the code themselves, end to
   end, of the unit rebuilt with unboxing across calls: at a state of the
   run of the unit at a return of the code, the type that the result types
   give a result, rewritten under the metadata of the node of the result,
   holds of the value of the argument at the rebuild of that return in the
   run of the rebuilt unit.

   This file is to be reviewed: [forwards], [return_not_forwarded] and the
   statements, against FlambdaReaperTypesReturnsSpec.v (the returns of code
   for the plain rebuild and the rebuild with changes of calling
   convention, whose premises these take) and
   FlambdaReaperTypesCallsReturnsSpec.v (the same at a [Let] after the
   return is bound). The proofs are in
   FlambdaReaperTypesCallsAtReturnProofs.v, which needs no review, with the
   simulation of FlambdaReaperTypesCallsShapesProofs.v.

   The place. The simulation of the unboxing across calls relates the
   state of the first rebuild (with changes of calling convention) at the
   rebuild of a return of code to a state of the second at a return of the
   rebuilt code, with their environments related
   (FlambdaReaperTypesCallsShapesProofs.return_main): there each variable
   that the second keeps plain has the same value in both, and each that it
   unboxes has its fields in the second. A state within a wrapper of both
   runs, about to apply the continuation of a call, is related by the
   values only, and its [Apply_cont] may be to the return continuation of
   code, for a call in tail position through wrappers; the relation tells
   such a state apart from a return of the code by the continuation, which
   no handler of the first rebuild applies as its whole body
   ([return_not_forwarded], below).

   The statements, each with [_landed] for the fixes to land
   (FlambdaReaperTypes.landed_fixes) and [_local] for a least solution of
   the rules with the fix of local fields
   (FlambdaReaperTypesCallsSpec.least_with):
   - [unbox_calls_at_return_type_end_to_end_statement]: at each state that
     the run of the unit, which does not go wrong, comes to and from which
     it steps, at a return of the code [id] whose argument of rank [i] is
     the variable [code_var] with the value [v], the type that the result
     types give [type_var], which holds of [v], rewritten under the
     metadata of the node [r] of the result of rank [i] of [id], holds of
     the value of [code_var] at a state that the run of the unit rebuilt
     with unboxing across calls comes to, at an [Apply_cont] to the return
     continuation of the code, where the rebuild does not unbox [code_var]
     (with the result types at a [Let] after [code_var], this is
     FlambdaReaperTypesCallsReturnsSpec
     .unbox_calls_code_result_type_end_to_end_statement). The local form
     with the fixes landed is
     [unbox_calls_at_return_end_to_end_local_landed_statement].
   - [calls_unboxed_at_return_type_end_to_end_statement]: the same where the
     rebuild unboxes [code_var] with the fields [fields] and the node [r] of
     the result with the fields [fields_r], [pairs] pairing the leaves of
     [fields_r] with variables of the fields of [code_var] as the rebuilt
     return gives them: the types of the leaves of the result rewritten at
     [r] hold of the values of those variables there. The local form with
     the fixes landed is [calls_unboxed_at_return_local_landed_statement].
   - [calls_unboxed_pairs_at_return_end_to_end_statement]: the same with
     no premise on the pairs: the fragment of the unboxing across calls
     ([calls_premises]) checks the returns of code, and gives an unboxed
     result an argument unboxed alike, whose fields pair with those of the
     result ([pairs], in the conclusion). The local form with the fixes
     landed is [calls_unboxed_pairs_at_return_local_landed_statement].
     [calls_unboxed_code_result_pairs_end_to_end_statement] (and
     [calls_unboxed_code_result_pairs_local_landed_statement]) is
     FlambdaReaperTypesCallsReturnsSpec
     .calls_unboxed_code_result_end_to_end_statement, at a [Let] after the
     return is bound, with the pairs read off the fragment so.
   - [calls_at_return_example_statement]: the unit of
     FlambdaReaperTypesCallsSpec.UnboxCallsExample, at the return of [x42]
     in [let x42 = [x43; 9] in return x42], where no [Let] of the frame
     follows the binding of [x42]: the rebuild unboxes [x42] into the
     variable 62 of its field 0 and the result of the code into the
     variable 63; the type of the field of the result, rewritten, is [= 8],
     and the run of the rebuilt unit comes, at the return of 62, to a state
     where 62 is bound to 8, of which it holds.

   Of the premises: those of
   FlambdaReaperTypesReturnsSpec.code_result_type_end_to_end_statement
   ([unit_premises], [return_premises] at the variable [code_var], a
   variable of the unit) and of the refinement of the unit by its rebuild
   with unboxing across calls ([calls_premises]); that the unit does not go
   wrong, as for the third run of FlambdaReaperTypesCallsSpec.v; and that
   no handler of the unit rebuilt with changes of calling convention
   applies the return continuation of the code as its whole body
   ([return_not_forwarded]). The last excludes the wrappers that that
   rebuild makes for a call in tail position in the code to code that
   changes its calling convention, and a handler of the unit whose whole
   body is a return of the code. For an unboxed result, as in
   FlambdaReaperTypesCallsReturnsSpec.v, the rebuild unboxes the node of
   the result, and, but in the [_pairs] statements, the fields of
   [code_var] pair with those of the result. A kept [code_var] is a
   variable of the unit, as in [third_run_premises].

   What is left out:
   - The positions of the results among the arguments of the rebuilt
     return. The simulation keeps the shapes of the results of the code at
     its return continuation
     (FlambdaReaperTypesCallsShapesProofs.return_shapes: the values of the
     arguments of the second run are related to those of the first at the
     shapes of the results, [cs_results]), but the arguments of the first
     rebuild's return are those of the unit at the mask that its relation
     (FlambdaReaperRebuildProofs.related) has for the return continuation
     where the run is, which that relation ties to the continuation that
     the code returns to, not to the decisions of the code. So the
     statements are of the variables, as those of
     FlambdaReaperTypesReturnsSpec.v.
   - The returns through wrappers in tail position (the premise
     [return_not_forwarded]). *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaPrimitiveSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperRebuild FlambdaReaperFlowSpec
  FlambdaReaperLeastSpec FlambdaReaperLocalFields FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperTypesTermSpec
  FlambdaReaperCallingConventions FlambdaReaperTypesCallsSpec
  FlambdaReaperTypesReturnsSpec FlambdaReaperTypesCallsReturnsSpec.
From OxCamlFlambda2 Require FlambdaReaperRebuildSpec FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaRenameApartSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeMeaningSpec FlambdaBindingTime FlambdaTypingEnv
  FlambdaTypingEnvSpec.
Import ListNotations.

(* ======================================================================== *)
(* The premise                                                              *)
(* ======================================================================== *)

(* The continuations that the handlers of a term apply as their whole body
   ([Handler ps metadata (Apply_cont ac)]), in its handlers and its code
   too. *)
Fixpoint forwards (e : expr) : list continuation :=
  match e with
  | Let _ _ _ body => forwards body
  | Let_static bindings body =>
    flat_map binding_forwards bindings ++ forwards body
  | Let_cont_non_recursive _ h body => handler_forwards h ++ forwards body
  | Let_cont_recursive handlers body =>
    flat_map (fun '(_, h) => handler_forwards h) handlers ++ forwards body
  | Apply _ | Apply_cont _ | Switch _ _ | Invalid => []
  end
with handler_forwards (h : continuation_handler) : list continuation :=
  match h with
  | Handler _ _ (Apply_cont ac) => [ac_continuation ac]
  | Handler _ _ handler => forwards handler
  end
with binding_forwards (binding : static_binding) : list continuation :=
  match binding with
  | Bind_code _ c => code_forwards c
  | Bind_deleted_code _ | Bind_symbol _ _ => []
  end
with code_forwards (c : code) : list continuation :=
  match c with
  | Code _ _ _ _ _ body => forwards body
  end.

(* The unit rebuilt with changes of calling convention, the first rebuild
   that the unboxing across calls refines. *)
Definition cc_rebuilt (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (preserve_direct_calls : bool) : expr :=
  rebuild_unit_cc_from_tables (traverse_unit flag u e) T cannot_change
    (unit_code_deps flag u e) preserve_direct_calls e.

(* No handler of the unit rebuilt with changes of calling convention
   applies the return continuation of the code [id] as its whole body. *)
Definition return_not_forwarded (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (preserve_direct_calls : bool) (id : code_id) : Prop :=
  ∀ c : code,
    (id, c) ∈ unit_codes e ->
    code_return_continuation c
    ∉ forwards (cc_rebuilt flag u e T cannot_change preserve_direct_calls).

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The type of the result, rewritten under the metadata of its node, holds
   of the value of [code_var] at a state at a return of the code that the
   run of the unit rebuilt with unboxing across calls comes to. *)
Definition unbox_calls_at_return_with (local : bool) (fx : fixes) : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node)
    (preserve_direct_calls : bool) (nr : code_id -> bool)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (valuation valuation' : env) (n : nat) (s : state) (id : code_id)
    (i : nat) (code_var : variable) (r : node) (type_var : variable)
    (v : value),
    unit_premises local flag is_local u e T sets ->
    calls_premises flag u e T cannot_change dominated to_unbox nr ->
    return_premises false flag u e T n s id i (Var code_var) r tenv canon
      valuation valuation' type_var v ->
    ~ behaves (initial_state e) Goes_wrong ->
    return_not_forwarded flag u e T cannot_change preserve_direct_calls id ->
    code_var ∈ FlambdaRenameApartSpec.variables_of e ->
    Keyed.lookup node_eqb (Node_variable code_var)
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit flag u e) T dominated to_unbox e))
    = None ->
    ∃ (m : nat) (t : state) (ac' : apply_cont) (v' : value),
      run m
        (initial_state
           (calls_rebuilt flag u e T cannot_change dominated to_unbox
              preserve_direct_calls))
      = Step t
      ∧ state_expr t = Apply_cont ac'
      ∧ (∃ c : code,
           (id, c) ∈ unit_codes e
           ∧ ac_continuation ac' = code_return_continuation c)
      ∧ lookup code_var (state_vars t) = Some v'
      ∧ type_satisfied (state_statics t) valuation' v'
          (rewrite_result_type_at fx
             (plain_context is_local (traverse_unit flag u e) T sets) tenv
             canon r type_var).

Definition unbox_calls_at_return_type_end_to_end_statement : Prop :=
  unbox_calls_at_return_with false all_fixes.

Definition unbox_calls_at_return_type_end_to_end_landed_statement : Prop :=
  unbox_calls_at_return_with false landed_fixes.

Definition unbox_calls_at_return_type_end_to_end_local_statement : Prop :=
  unbox_calls_at_return_with true all_fixes.

Definition unbox_calls_at_return_end_to_end_local_landed_statement : Prop :=
  unbox_calls_at_return_with true landed_fixes.

(* An unboxed result: where the rebuild unboxes [code_var] with [fields]
   and the node [r] of the result with [fields_r], and [pairs] pairs the
   leaves of [fields_r] with variables of the fields of [code_var] (as
   FlambdaReaperUnboxing.unboxed_field_pairs pairs them), the types of the
   leaves of the result, rewritten at its node, hold of the values [ws] of
   those variables at a state at a return of the code that the run of the
   rebuilt unit comes to. *)
Definition calls_unboxed_at_return_with (local : bool) (fx : fixes) : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node)
    (preserve_direct_calls : bool) (nr : code_id -> bool)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (valuation valuation' : env) (n : nat) (s : state) (id : code_id)
    (i : nat) (code_var : variable) (r : node) (type_var : variable)
    (fields fields_r : FlambdaReaperUnboxing.unboxed_fields)
    (pairs : list (variable * variable * flambda_kind)) (v : value),
    unit_premises local flag is_local u e T sets ->
    calls_premises flag u e T cannot_change dominated to_unbox nr ->
    return_premises false flag u e T n s id i (Var code_var) r tenv canon
      valuation valuation' type_var v ->
    ~ behaves (initial_state e) Goes_wrong ->
    return_not_forwarded flag u e T cannot_change preserve_direct_calls id ->
    Keyed.lookup node_eqb (Node_variable code_var)
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit flag u e) T dominated to_unbox e))
    = Some fields ->
    Keyed.lookup node_eqb r
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit flag u e) T dominated to_unbox e))
    = Some fields_r ->
    FlambdaReaperUnboxing.unboxed_field_pairs Value
      (FlambdaReaperUnboxing.Unboxed fields_r)
      (FlambdaReaperUnboxing.Unboxed fields)
    = Some pairs ->
    ∃ (m : nat) (t : state) (ac' : apply_cont) (ws : list value),
      run m
        (initial_state
           (calls_rebuilt flag u e T cannot_change dominated to_unbox
              preserve_direct_calls))
      = Step t
      ∧ state_expr t = Apply_cont ac'
      ∧ (∃ c : code,
           (id, c) ∈ unit_codes e
           ∧ ac_continuation ac' = code_return_continuation c)
      ∧ Forall2
          (fun (xyk : variable * variable * flambda_kind) (w : value) =>
             lookup (snd (fst xyk)) (state_vars t) = Some w)
          pairs ws
      ∧ Forall2 (type_satisfied (state_statics t) valuation') ws
          (rewrite_unboxed_result_type_at fx
             (plain_context is_local (traverse_unit flag u e) T sets) tenv
             (FlambdaReaperUnboxing.bound_code_my_closures e) canon r
             type_var fields_r).

Definition calls_unboxed_at_return_type_end_to_end_statement : Prop :=
  calls_unboxed_at_return_with false all_fixes.

Definition calls_unboxed_at_return_type_end_to_end_landed_statement : Prop :=
  calls_unboxed_at_return_with false landed_fixes.

Definition calls_unboxed_at_return_type_end_to_end_local_statement : Prop :=
  calls_unboxed_at_return_with true all_fixes.

Definition calls_unboxed_at_return_local_landed_statement : Prop :=
  calls_unboxed_at_return_with true landed_fixes.

(* The same with the pairs of the fields of the result with those of
   [code_var] read off the fragment ([calls_premises]): its check of the
   returns of code gives an unboxed result an argument unboxed alike
   (FlambdaReaperUnboxingRefinesSpec.unboxed_arg_ok), whose fields pair
   with those of the result. *)
Definition calls_unboxed_pairs_at_return_with (local : bool) (fx : fixes)
    : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node)
    (preserve_direct_calls : bool) (nr : code_id -> bool)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (valuation valuation' : env) (n : nat) (s : state) (id : code_id)
    (i : nat) (code_var : variable) (r : node) (type_var : variable)
    (fields fields_r : FlambdaReaperUnboxing.unboxed_fields) (v : value),
    unit_premises local flag is_local u e T sets ->
    calls_premises flag u e T cannot_change dominated to_unbox nr ->
    return_premises false flag u e T n s id i (Var code_var) r tenv canon
      valuation valuation' type_var v ->
    ~ behaves (initial_state e) Goes_wrong ->
    return_not_forwarded flag u e T cannot_change preserve_direct_calls id ->
    Keyed.lookup node_eqb (Node_variable code_var)
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit flag u e) T dominated to_unbox e))
    = Some fields ->
    Keyed.lookup node_eqb r
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit flag u e) T dominated to_unbox e))
    = Some fields_r ->
    ∃ (pairs : list (variable * variable * flambda_kind)) (m : nat)
      (t : state) (ac' : apply_cont) (ws : list value),
      FlambdaReaperUnboxing.unboxed_field_pairs Value
        (FlambdaReaperUnboxing.Unboxed fields_r)
        (FlambdaReaperUnboxing.Unboxed fields)
      = Some pairs
      ∧ run m
          (initial_state
             (calls_rebuilt flag u e T cannot_change dominated to_unbox
                preserve_direct_calls))
        = Step t
      ∧ state_expr t = Apply_cont ac'
      ∧ (∃ c : code,
           (id, c) ∈ unit_codes e
           ∧ ac_continuation ac' = code_return_continuation c)
      ∧ Forall2
          (fun (xyk : variable * variable * flambda_kind) (w : value) =>
             lookup (snd (fst xyk)) (state_vars t) = Some w)
          pairs ws
      ∧ Forall2 (type_satisfied (state_statics t) valuation') ws
          (rewrite_unboxed_result_type_at fx
             (plain_context is_local (traverse_unit flag u e) T sets) tenv
             (FlambdaReaperUnboxing.bound_code_my_closures e) canon r
             type_var fields_r).

Definition calls_unboxed_pairs_at_return_end_to_end_statement : Prop :=
  calls_unboxed_pairs_at_return_with false all_fixes.

Definition calls_unboxed_pairs_at_return_end_to_end_landed_statement : Prop :=
  calls_unboxed_pairs_at_return_with false landed_fixes.

Definition calls_unboxed_pairs_at_return_end_to_end_local_statement : Prop :=
  calls_unboxed_pairs_at_return_with true all_fixes.

Definition calls_unboxed_pairs_at_return_local_landed_statement : Prop :=
  calls_unboxed_pairs_at_return_with true landed_fixes.

(* FlambdaReaperTypesCallsReturnsSpec.calls_unboxed_code_result_with, at a
   [Let] after [code_var] is bound, with the pairs read off the fragment as
   above. *)
Definition calls_unboxed_code_result_pairs_with (local : bool) (fx : fixes)
    : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node)
    (preserve_direct_calls : bool) (nr : code_id -> bool)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (valuation valuation' : env) (n : nat) (s : state) (id : code_id)
    (i : nat) (code_var : variable) (r : node) (type_var : variable)
    (fields fields_r : FlambdaReaperUnboxing.unboxed_fields) (v : value),
    unit_premises local flag is_local u e T sets ->
    calls_premises flag u e T cannot_change dominated to_unbox nr ->
    result_premises (traverse_unit flag u e) T e n s tenv canon valuation
      valuation' code_var type_var v ->
    third_run_premises (traverse_unit flag u e) T e s code_var ->
    Keyed.lookup node_eqb (Node_variable code_var)
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit flag u e) T dominated to_unbox e))
    = Some fields ->
    returns_variable e id i code_var ->
    result_node flag u e id i = Some r ->
    Keyed.lookup node_eqb r
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit flag u e) T dominated to_unbox e))
    = Some fields_r ->
    ∃ (pairs : list (variable * variable * flambda_kind)) (m : nat)
      (t : state) (ws : list value),
      FlambdaReaperUnboxing.unboxed_field_pairs Value
        (FlambdaReaperUnboxing.Unboxed fields_r)
        (FlambdaReaperUnboxing.Unboxed fields)
      = Some pairs
      ∧ run m
          (initial_state
             (calls_rebuilt flag u e T cannot_change dominated to_unbox
                preserve_direct_calls))
        = Step t
      ∧ Forall2
          (fun (xyk : variable * variable * flambda_kind) (w : value) =>
             lookup (snd (fst xyk)) (state_vars t) = Some w)
          pairs ws
      ∧ Forall2 (type_satisfied (state_statics t) valuation') ws
          (rewrite_unboxed_result_type_at fx
             (plain_context is_local (traverse_unit flag u e) T sets) tenv
             (FlambdaReaperUnboxing.bound_code_my_closures e) canon r
             type_var fields_r).

Definition calls_unboxed_code_result_pairs_end_to_end_statement : Prop :=
  calls_unboxed_code_result_pairs_with false all_fixes.

Definition calls_unboxed_code_result_pairs_end_to_end_landed_statement : Prop :=
  calls_unboxed_code_result_pairs_with false landed_fixes.

Definition calls_unboxed_code_result_pairs_end_to_end_local_statement : Prop :=
  calls_unboxed_code_result_pairs_with true all_fixes.

Definition calls_unboxed_code_result_pairs_local_landed_statement : Prop :=
  calls_unboxed_code_result_pairs_with true landed_fixes.

(* ======================================================================== *)
(* An example                                                               *)
(* ======================================================================== *)

(* The unit of FlambdaReaperTypesCallsSpec.UnboxCallsExample, at the
   return of [x42] in the code 50:

     code 50 (x40) =                  (my_closure 41, return 3)
       let x43 = x40.(1) in
       let x42 = [x43; 9] in
       return x42

   No [Let] of the frame follows the binding of [x42]. The rules unbox
   [x42] into the variable 62 of its field 0, and the result of the code,
   the made node 3, into the variable 63 of its field 0; the rebuilt code
   returns 62 (FlambdaReaperUnboxingRefinesSpec.CallExample.rebuilt). The
   result types are those of FlambdaReaperTypesReturnsSpec
   .CodeResultExample: the variable 91, a block whose fields are 8 and
   9. *)
Module AtReturnExample.

Local Open Scope positive_scope.

(* The unboxed fields of [x42] and of the result. *)
Definition fields : FlambdaReaperUnboxing.unboxed_fields :=
  [(Field_block 0 Value, FlambdaReaperUnboxing.Not_unboxed 62)].

Definition fields_r : FlambdaReaperUnboxing.unboxed_fields :=
  [(Field_block 0 Value, FlambdaReaperUnboxing.Not_unboxed 63)].

Definition pairs : list (variable * variable * flambda_kind) :=
  [(63, 62, Value)].

End AtReturnExample.

(* The unit meets the premises of
   [calls_unboxed_at_return_type_end_to_end_statement], with the tables of
   the least solution, no local field, the set of closures of [x60], the
   code 50 taken to never return by none, and, at the state of the run of
   the unit at the return of [x42] (7 steps), [x42] bound to [8; 9], the
   variable 91 of the result types at [8; 9]; no handler of the unit
   rebuilt with changes of calling convention applies the return
   continuation 3 as its whole body; the rules unbox [x42] and the made
   node 3 as above, and the leaf of the result pairs with 62. The type of
   the field of the result, rewritten, is [= 8]; the run of the rebuilt
   unit comes, in 7 steps, to the return of 62 to the continuation 3,
   where 62 is bound to 8, of which it holds. *)
Definition calls_at_return_example_with (fx : fixes) : Prop :=
  unit_premises false Auto FlambdaReaperUnboxing.Examples.no_local
    FlambdaReaperUnboxing.Examples.interface UnboxCallsExample.unit_expr
    UnboxCallsExample.tables UnboxCallsExample.sets
  ∧ calls_premises Auto FlambdaReaperUnboxing.Examples.interface
      UnboxCallsExample.unit_expr UnboxCallsExample.tables
      UnboxCallsExample.cannot_change UnboxCallsExample.dominated
      UnboxCallsExample.to_unbox (fun _ => false)
  ∧ (∃ s : state,
       return_premises false Auto FlambdaReaperUnboxing.Examples.interface
         UnboxCallsExample.unit_expr UnboxCallsExample.tables 7 s 50%positive
         0 (Var 42%positive) (Node_made 3) CodeResultExample.tenv
         UnboxCallsExample.canon CodeResultExample.valuation
         CodeResultExample.valuation 91%positive CodeResultExample.result)
  ∧ ~ behaves (initial_state UnboxCallsExample.unit_expr) Goes_wrong
  ∧ return_not_forwarded Auto FlambdaReaperUnboxing.Examples.interface
      UnboxCallsExample.unit_expr UnboxCallsExample.tables
      UnboxCallsExample.cannot_change true 50%positive
  ∧ Keyed.lookup node_eqb (Node_variable 42%positive)
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields UnboxCallsExample.facts
              UnboxCallsExample.tables UnboxCallsExample.dominated
              UnboxCallsExample.to_unbox UnboxCallsExample.unit_expr))
    = Some AtReturnExample.fields
  ∧ Keyed.lookup node_eqb (Node_made 3)
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields UnboxCallsExample.facts
              UnboxCallsExample.tables UnboxCallsExample.dominated
              UnboxCallsExample.to_unbox UnboxCallsExample.unit_expr))
    = Some AtReturnExample.fields_r
  ∧ FlambdaReaperUnboxing.unboxed_field_pairs Value
      (FlambdaReaperUnboxing.Unboxed AtReturnExample.fields_r)
      (FlambdaReaperUnboxing.Unboxed AtReturnExample.fields)
    = Some AtReturnExample.pairs
  ∧ calls_rebuilt Auto FlambdaReaperUnboxing.Examples.interface
      UnboxCallsExample.unit_expr UnboxCallsExample.tables
      UnboxCallsExample.cannot_change UnboxCallsExample.dominated
      UnboxCallsExample.to_unbox true
    = UnboxCallsExample.rebuilt
  ∧ rewrite_unboxed_result_type_at fx
      (plain_context FlambdaReaperUnboxing.Examples.no_local
         UnboxCallsExample.facts UnboxCallsExample.tables
         UnboxCallsExample.sets)
      CodeResultExample.tenv
      (FlambdaReaperUnboxing.bound_code_my_closures
         UnboxCallsExample.unit_expr)
      UnboxCallsExample.canon (Node_made 3) 91%positive
      AtReturnExample.fields_r
    = [this_tagged_immediate 8%Z]
  ∧ ∃ (t : state) (ac' : apply_cont),
      run 7 (initial_state UnboxCallsExample.rebuilt) = Step t
      ∧ state_expr t = Apply_cont ac'
      ∧ ac_continuation ac' = 3%positive
      ∧ lookup 62%positive (state_vars t)
        = Some (Value_const (Tagged_immediate 8))
      ∧ type_satisfied (state_statics t) CodeResultExample.valuation
          (Value_const (Tagged_immediate 8)) (this_tagged_immediate 8%Z).

Definition calls_at_return_example_statement : Prop :=
  calls_at_return_example_with all_fixes.

Definition calls_at_return_example_landed_statement : Prop :=
  calls_at_return_example_with landed_fixes.
