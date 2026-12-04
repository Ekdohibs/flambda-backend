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

(* The statements of the result types of the variables of code that the
   unboxing unboxes (FlambdaReaperTypesSpec.v,
   [rewrite_unboxed_result_type_sound_statement] and its forms), for the
   tables of the compiler's schedule
   (FlambdaReaperScheduleSpec.schedule_solution), and, with local fields,
   for those of the schedule with the rule of the fix
   (FlambdaReaperScheduleLocalSpec.schedule_solution_local), in place of
   a least solution.

   This file is to be reviewed: the statements, each a copy of the
   statement of FlambdaReaperTypesSpec.v named before it, with
   [schedule_solution] or [schedule_solution_local] in place of
   [least_solution] or [least_solution_local]. The proofs are
   FlambdaReaperTypesScheduleUnboxedProofs.v, which needs no review.

   The proof of those statements reads of the solution what the
   rewriting reads of it (FlambdaReaperTypesScheduleSpec.v), which the
   tables of the schedule, with the fix or not, have. Nothing is found
   false. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaPrimitiveSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperRebuild FlambdaReaperFlowSpec
  FlambdaReaperLeastSpec FlambdaReaperLocalFields FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperScheduleSpec
  FlambdaReaperScheduleLocalSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesCallsSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeMeaningSpec FlambdaBindingTime FlambdaTypingEnv
  FlambdaTypingEnvSpec.
Import ListNotations.

(* FlambdaReaperTypesSpec.rewrite_unboxed_result_type_sound_with. *)
Definition schedule_unboxed_result_type_sound_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (code_var type_var : variable)
    (fields : FlambdaReaperUnboxing.unboxed_fields) (v v_mid : value)
    (ws : list value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    block_fields_of_one_kind (graph_of_facts F) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses F T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields F T dominated to_unbox
              e))
    = true ->
    Keyed.lookup node_eqb (Node_variable code_var)
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields F T dominated to_unbox
              e))
    = Some fields ->
    lookup type_var valuation = Some v ->
    rebuilt_value (graph_of_facts F) (solution_of_tables T) v
      (Node_variable code_var) v_mid ->
    unboxed_values fields v_mid ws ->
    Forall2 (type_satisfied statics' valuation') ws
      (rewrite_unboxed_result_type fx (plain_context is_local F T sets) tenv
         (FlambdaReaperUnboxing.bound_code_my_closures e) canon code_var
         type_var fields).

Definition schedule_unboxed_result_type_sound_statement : Prop :=
  schedule_unboxed_result_type_sound_with all_fixes.

Definition schedule_unboxed_result_type_sound_landed_statement : Prop :=
  schedule_unboxed_result_type_sound_with landed_fixes.

(* FlambdaReaperTypesSpec.rewrite_unaliased_unboxed_result_type_sound_with. *)
Definition schedule_unaliased_unboxed_result_type_sound_with (fx : fixes)
    : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (code_var type_var : variable)
    (fields : FlambdaReaperUnboxing.unboxed_fields) (v v_mid : value)
    (ws : list value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    block_fields_of_one_kind (graph_of_facts F) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    static_sets_whole (solution_of_tables T) statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses F T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields F T dominated to_unbox
              e))
    = true ->
    Keyed.lookup node_eqb (Node_variable code_var)
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields F T dominated to_unbox
              e))
    = Some fields ->
    lookup type_var valuation = Some v ->
    rebuilt_value (graph_of_facts F) (solution_of_tables T) v
      (Node_variable code_var) v_mid ->
    unboxed_values fields v_mid ws ->
    Forall2 (type_satisfied statics' valuation') ws
      (rewrite_unboxed_result_type fx (plain_context is_local F T sets)
         tenv (FlambdaReaperUnboxing.bound_code_my_closures e) canon code_var
         type_var fields).

Definition schedule_unaliased_unboxed_result_type_sound_statement : Prop :=
  schedule_unaliased_unboxed_result_type_sound_with all_fixes.

Definition schedule_unaliased_unboxed_result_type_sound_landed_statement : Prop
  :=
  schedule_unaliased_unboxed_result_type_sound_with landed_fixes.

(* FlambdaReaperTypesSpec.rewrite_unboxed_result_type_sound_local_with. *)
Definition schedule_unboxed_result_type_sound_local_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (code_var type_var : variable)
    (fields : FlambdaReaperUnboxing.unboxed_fields) (v v_mid : value)
    (ws : list value),
    schedule_solution_local is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    block_fields_of_one_kind (graph_of_facts F) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses F T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields F T dominated to_unbox
              e))
    = true ->
    Keyed.lookup node_eqb (Node_variable code_var)
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields F T dominated to_unbox
              e))
    = Some fields ->
    lookup type_var valuation = Some v ->
    rebuilt_value (graph_of_facts F) (solution_of_tables T) v
      (Node_variable code_var) v_mid ->
    unboxed_values fields v_mid ws ->
    Forall2 (type_satisfied statics' valuation') ws
      (rewrite_unboxed_result_type fx (plain_context is_local F T sets)
         tenv (FlambdaReaperUnboxing.bound_code_my_closures e) canon code_var
         type_var fields).

Definition schedule_unboxed_result_type_sound_local_statement : Prop :=
  schedule_unboxed_result_type_sound_local_with all_fixes.

Definition schedule_unboxed_result_type_sound_local_landed_statement : Prop :=
  schedule_unboxed_result_type_sound_local_with landed_fixes.

(* FlambdaReaperTypesSpec
   .rewrite_unaliased_unboxed_result_type_sound_local_with. *)
Definition schedule_unaliased_unboxed_result_local_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (code_var type_var : variable)
    (fields : FlambdaReaperUnboxing.unboxed_fields) (v v_mid : value)
    (ws : list value),
    schedule_solution_local is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    block_fields_of_one_kind (graph_of_facts F) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    static_sets_whole (solution_of_tables T) statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses F T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields F T dominated to_unbox
              e))
    = true ->
    Keyed.lookup node_eqb (Node_variable code_var)
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields F T dominated to_unbox
              e))
    = Some fields ->
    lookup type_var valuation = Some v ->
    rebuilt_value (graph_of_facts F) (solution_of_tables T) v
      (Node_variable code_var) v_mid ->
    unboxed_values fields v_mid ws ->
    Forall2 (type_satisfied statics' valuation') ws
      (rewrite_unboxed_result_type fx (plain_context is_local F T sets)
         tenv (FlambdaReaperUnboxing.bound_code_my_closures e) canon code_var
         type_var fields).

Definition schedule_unaliased_unboxed_result_local_statement : Prop :=
  schedule_unaliased_unboxed_result_local_with all_fixes.

Definition schedule_unaliased_unboxed_result_local_landed_statement : Prop :=
  schedule_unaliased_unboxed_result_local_with landed_fixes.
