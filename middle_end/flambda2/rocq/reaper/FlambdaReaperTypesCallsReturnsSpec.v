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

(* The result types of code at the results of the code, end to end, of the
   unit rebuilt with unboxing across calls: the type that the result types
   give a result of code, rewritten under the metadata of the node of the
   result, holds of the value that the run of the rebuilt unit has for the
   argument of a return of the code.

   This file is to be reviewed: [returns_variable] and the statements,
   against FlambdaReaperTypesReturnsSpec.v (the results of code for the
   plain rebuild and the rebuild with changes of calling convention) and
   FlambdaReaperTypesCallsSpec.v (the result types at the variables of the
   unit rebuilt with unboxing across calls, whose premises these take).
   The proofs are in FlambdaReaperTypesCallsReturnsProofs.v, which needs
   no review.

   The place. The simulation of the unboxing across calls
   (FlambdaReaperUnboxingRefinesCallsSimProofs.related2) relates the
   environments of the two rebuilt units at the states where the first is
   at a [Let]: there each variable that the second keeps plain has the
   same value in both, and each that it unboxes has its fields in the
   second. At a return of code, which is an [Apply_cont], it relates the
   arguments at the shapes that it keeps for the return continuation
   ([related_main], [ac_rel2]), or their values at the shapes of the
   continuation that the code returns to ([related_pending]); neither need
   be the shapes of the results of the code, and at a shape [Psh_dead] the
   second run may give anything of its kind. So the
   statements here, as those of the variables in
   FlambdaReaperTypesCallsSpec.v ([third_run_premises]), are at a [Let]
   of a variable with a use that the run of the unit comes to: there the
   variable [code_var], the argument of rank [i] of a return of the code
   [id], has the value [v] of which the type of the result holds. The
   variable is bound once, so that it has that value at the return of the
   frame where it is bound.

   The statements, each with [_landed] for the fixes to land
   (FlambdaReaperTypes.landed_fixes) and [_local] for a least solution of
   the rules with the fix of local fields
   (FlambdaReaperTypesCallsSpec.least_with):
   - [unbox_calls_code_result_type_end_to_end_statement]: at a [Let] of a
     variable with a use that the run of the unit, which does not go
     wrong, comes to, where the variable [code_var] of the argument of
     rank [i] of a return of the code [id] has the value [v], the type that
     the result types give [type_var], which holds of [v], rewritten under
     the metadata of the node [r] of the result of rank [i] of [id], holds
     of the value of [code_var] at a state that the run of the unit
     rebuilt with unboxing across calls comes to, where the rebuild does
     not unbox [code_var]. The local form with the fixes landed is
     [unbox_calls_code_result_end_to_end_local_landed_statement].
   - [calls_unboxed_code_result_end_to_end_statement]: the same where the
     rebuild unboxes [code_var] with the fields [fields] and the node [r]
     of the result with the fields [fields_r], and the return gives the
     result the variables of the fields of [code_var] that
     FlambdaReaperUnboxing.unboxed_field_pairs pairs with the leaves of
     [fields_r] ([pairs]): the types of the leaves of [fields_r]
     ([rewrite_unboxed_result_type_at], the types that the compiler gives
     the new results), rewritten at [r], hold of the values of those
     variables at a state that the run of the rebuilt unit comes to. The
     local form with the fixes landed is
     [calls_unboxed_code_result_local_landed_statement].
   - [rewrite_unboxed_result_type_at_variable_statement]: at the node of
     a variable, [rewrite_unboxed_result_type_at] is
     FlambdaReaperTypes.rewrite_unboxed_result_type of the variable.

   Of the premises: those of
   FlambdaReaperTypesCallsSpec.unbox_calls_result_type_end_to_end_statement
   ([unit_premises], [calls_premises], [result_premises],
   [third_run_premises] and that the rebuild does not unbox [code_var]),
   and that the result has a use, as in FlambdaReaperTypesReturnsSpec.v;
   for an unboxed result, those of
   FlambdaReaperTypesCallsSpec.calls_unboxed_result_type_end_to_end_statement,
   that the rebuild unboxes the node of the result, and that the fields of
   [code_var] pair with those of the result, as the rebuilt return gives
   them (FlambdaReaperUnboxingRefinesCallsSimProofs.args_rel2_unboxed).

   What is left out:
   - The states at the returns themselves: the simulation would have to
     keep, in the body of code, the shapes of the results of the code at
     its return continuation ([code_K] of the shape of the code), which
     its relation of continuations ([conts_rel], [cont_rel]) does not
     record. They are in FlambdaReaperTypesCallsAtReturnSpec.v, with the
     simulation that keeps them (FlambdaReaperTypesCallsShapesProofs.v),
     as are the unboxed results with the pairs read off the fragment. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaPrimitiveSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperRebuild FlambdaReaperFlowSpec
  FlambdaReaperLeastSpec FlambdaReaperLocalFields FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperTypesTermSpec
  FlambdaReaperCallingConventions FlambdaReaperTypesCallsSpec
  FlambdaReaperTypesReturnsSpec.
From OxCamlFlambda2 Require FlambdaReaperRebuildSpec FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperDeadFramesSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeMeaningSpec FlambdaBindingTime FlambdaTypingEnv
  FlambdaTypingEnvSpec.
Import ListNotations.

(* ======================================================================== *)
(* The premises                                                             *)
(* ======================================================================== *)

(* The variable [code_var] is the argument of rank [i] of a return of the
   code [id] that the unit binds: of an [Apply_cont] of its body to its
   return continuation, not under a binding of it. *)
Definition returns_variable (e : expr) (id : code_id) (i : nat)
    (code_var : variable) : Prop :=
  ∃ (c : code) (ac : apply_cont),
    (id, c) ∈ unit_codes e
    ∧ ac
      ∈ FlambdaReaperDeadFramesSpec.applies_to (code_return_continuation c)
          (code_body c)
    ∧ nth_error (ac_args ac) i = Some (Var code_var).

(* ======================================================================== *)
(* The types of an unboxed result                                           *)
(* ======================================================================== *)

(* FlambdaReaperTypes.unboxed_var_leaves of the node [x]: the leaves of the
   unboxed fields [fields] of [x], from its allocation
   ([get_single_source]) and its uses ([get_usages]). The compiler gives
   [rewrite_result_types] the variables of [code_dep.return], whose nodes
   are the nodes of the results ([result_node]). *)
Definition unboxed_node_leaves (ctx : rewrite_context)
    (cm : finite_map variable) (x : node)
    (fields : FlambdaReaperUnboxing.unboxed_fields) : list unboxed_leaf :=
  match get_usages ctx x, get_single_source ctx x with
  | Ok usages, Ok allocation_point =>
    unboxed_leaves ctx cm Value usages allocation_point
      (FlambdaReaperUnboxing.Unboxed fields)
  | _, _ =>
    map (fun pk => (fst pk, snd pk, None))
      (unboxed_field_paths Value (FlambdaReaperUnboxing.Unboxed fields))
  end.

(* FlambdaReaperTypes.rewrite_unboxed_result_type at the node [x]: the
   types of the new results of an unboxed result of code, one for each
   leaf of its fields, each the type at the path of the leaf in the type
   that the result types give [type_var], rewritten under the metadata of
   the leaf. At the node of a variable it is
   [rewrite_unboxed_result_type] of the variable
   ([rewrite_unboxed_result_type_at_variable_statement]). *)
Definition rewrite_unboxed_result_type_at (fx : fixes)
    (ctx : rewrite_context) (tenv : Typing_env.t) (cm : finite_map variable)
    (canon : canon_fn) (x : node) (type_var : variable)
    (fields : FlambdaReaperUnboxing.unboxed_fields) : list flambda_type :=
  map
    (fun p =>
       rewrite_arbitrary fx ctx tenv canon (rewrite_fuel tenv (snd p)) (fst p)
         (snd p))
    (map
       (fun l =>
          let '(path, k, m) := l in
          match m with
          | None => (At_least_one_source_no_usages, unknown k)
          | Some m =>
            (m, destructure_path tenv path (result_alias tenv type_var))
          end)
       (unboxed_node_leaves ctx cm x fields)).

Definition rewrite_unboxed_result_type_at_variable_statement : Prop :=
  ∀ (fx : fixes) (ctx : rewrite_context) (tenv : Typing_env.t)
    (cm : finite_map variable) (canon : canon_fn)
    (code_var type_var : variable)
    (fields : FlambdaReaperUnboxing.unboxed_fields),
    rewrite_unboxed_result_type fx ctx tenv cm canon code_var type_var fields
    = rewrite_unboxed_result_type_at fx ctx tenv cm canon
        (Node_variable code_var) type_var fields.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The type of the result, rewritten under the metadata of its node, holds
   of the value of [code_var] at a state that the run of the unit rebuilt
   with unboxing across calls comes to. *)
Definition unbox_calls_code_result_with (local : bool) (fx : fixes) : Prop :=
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
    result_premises (traverse_unit flag u e) T e n s tenv canon valuation
      valuation' code_var type_var v ->
    third_run_premises (traverse_unit flag u e) T e s code_var ->
    Keyed.lookup node_eqb (Node_variable code_var)
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit flag u e) T dominated to_unbox e))
    = None ->
    returns_variable e id i code_var ->
    result_node flag u e id i = Some r ->
    s_has_usage (solution_of_tables T) r = true ->
    ∃ (m : nat) (t : state) (v' : value),
      run m
        (initial_state
           (calls_rebuilt flag u e T cannot_change dominated to_unbox
              preserve_direct_calls))
      = Step t
      ∧ lookup code_var (state_vars t) = Some v'
      ∧ type_satisfied (state_statics t) valuation' v'
          (rewrite_result_type_at fx
             (plain_context is_local (traverse_unit flag u e) T sets) tenv
             canon r type_var).

Definition unbox_calls_code_result_type_end_to_end_statement : Prop :=
  unbox_calls_code_result_with false all_fixes.

Definition unbox_calls_code_result_type_end_to_end_landed_statement : Prop :=
  unbox_calls_code_result_with false landed_fixes.

Definition unbox_calls_code_result_type_end_to_end_local_statement : Prop :=
  unbox_calls_code_result_with true all_fixes.

Definition unbox_calls_code_result_end_to_end_local_landed_statement : Prop :=
  unbox_calls_code_result_with true landed_fixes.

(* An unboxed result: where the rebuild unboxes [code_var] with [fields]
   and the node [r] of the result with [fields_r], and the return gives
   the result the variables of the fields of [code_var] that [pairs] pairs
   with the leaves of [fields_r] (as
   FlambdaReaperUnboxing.unboxed_field_pairs pairs them), the types of the
   leaves of the result, rewritten at its node, hold of the values [ws] of
   those variables at a state that the run of the rebuilt unit comes
   to. *)
Definition calls_unboxed_code_result_with (local : bool) (fx : fixes)
    : Prop :=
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
    FlambdaReaperUnboxing.unboxed_field_pairs Value
      (FlambdaReaperUnboxing.Unboxed fields_r)
      (FlambdaReaperUnboxing.Unboxed fields)
    = Some pairs ->
    ∃ (m : nat) (t : state) (ws : list value),
      run m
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

Definition calls_unboxed_code_result_end_to_end_statement : Prop :=
  calls_unboxed_code_result_with false all_fixes.

Definition calls_unboxed_code_result_end_to_end_landed_statement : Prop :=
  calls_unboxed_code_result_with false landed_fixes.

Definition calls_unboxed_code_result_end_to_end_local_statement : Prop :=
  calls_unboxed_code_result_with true all_fixes.

Definition calls_unboxed_code_result_local_landed_statement : Prop :=
  calls_unboxed_code_result_with true landed_fixes.
