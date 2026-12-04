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

(* The statements of the closure types whose representation changes
   (FlambdaReaperTypesSpec.v, [rewrite_changed_type_sound_statement],
   [rewrite_stored_type_sound_statement],
   [rewrite_static_type_sound_statement], their forms with value slots,
   and with the fixes to land), for the tables of the compiler's schedule
   (FlambdaReaperScheduleSpec.schedule_solution) in place of a least
   solution.

   This file is to be reviewed: the statements, each a copy of the
   statement of FlambdaReaperTypesSpec.v named before it, of its name
   with [schedule_] in place of [rewrite_], with [schedule_solution] in
   place of [least_solution]. The proofs are
   FlambdaReaperTypesScheduleChangedProofs.v, which needs no review.

   The proofs of those statements read of the solution what the
   rewriting reads of it (FlambdaReaperTypesScheduleSpec.v), which the
   tables of the schedule have. Nothing is found false. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaPrimitiveSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperRebuild FlambdaReaperFlowSpec
  FlambdaReaperLeastSpec FlambdaReaperLocalFields FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesCallsSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeMeaningSpec FlambdaBindingTime FlambdaTypingEnv
  FlambdaTypingEnvSpec.
Import ListNotations.

(* FlambdaReaperTypesSpec.rewrite_changed_type_sound_with. *)
Definition schedule_changed_type_sound_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v_mid v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    static_sets_whole (solution_of_tables T) statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    changed_unstored (graph_of_facts F) (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e) ->
    reprs_of_sets (graph_of_facts F)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e) ->
    reprs_without_slots
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e) ->
    type_in_fragment_with true valuation t ->
    closure_in_set statics v <> None ->
    rebuilt_value (graph_of_facts F) (solution_of_tables T) v n v_mid ->
    metadata_at (solution_of_tables T) m n ->
    changed_at (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      n v_mid v' ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context F T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local F
                  T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local F T
            dominated to_unbox tcr e)
         fuel m t).

Definition schedule_changed_type_sound_statement : Prop :=
  schedule_changed_type_sound_with all_fixes.

Definition schedule_changed_type_sound_landed_statement : Prop :=
  schedule_changed_type_sound_with landed_fixes.

(* FlambdaReaperTypesSpec.rewrite_changed_type_sound_slots_with. *)
Definition schedule_changed_type_sound_slots_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v_mid v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    block_fields_of_one_kind (graph_of_facts F) ->
    function_slots_mutual (graph_of_facts F) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    static_sets_whole (solution_of_tables T) statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxing.check_dominated T dominated = true ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses F T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields F T dominated to_unbox
              e))
    = true ->
    changed_unstored (graph_of_facts F) (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e) ->
    reprs_of_sets (graph_of_facts F)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e) ->
    type_in_fragment_with true valuation t ->
    closure_in_set statics v <> None ->
    rebuilt_value (graph_of_facts F) (solution_of_tables T) v n v_mid ->
    metadata_at (solution_of_tables T) m n ->
    changed_at (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      n v_mid v' ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context F T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local F
                  T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local F T
            dominated to_unbox tcr e)
         fuel m t).

Definition schedule_changed_type_sound_slots_statement : Prop :=
  schedule_changed_type_sound_slots_with all_fixes.

Definition schedule_changed_type_sound_slots_landed_statement : Prop :=
  schedule_changed_type_sound_slots_with landed_fixes.

(* FlambdaReaperTypesSpec.rewrite_stored_type_sound_with. *)
Definition schedule_stored_type_sound_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_changed (graph_of_facts F) (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      statics statics' ->
    static_sets_whole_unchanged (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    reprs_of_sets (graph_of_facts F)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e) ->
    reprs_without_slots
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e) ->
    type_in_fragment_with true valuation t ->
    rebuilt_changed (graph_of_facts F) (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      v n v' ->
    metadata_at (solution_of_tables T) m n ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context F T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local F
                  T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local F T
            dominated to_unbox tcr e)
         fuel m t).

Definition schedule_stored_type_sound_statement : Prop :=
  schedule_stored_type_sound_with all_fixes.

Definition schedule_stored_type_sound_landed_statement : Prop :=
  schedule_stored_type_sound_with landed_fixes.

(* FlambdaReaperTypesSpec.rewrite_stored_type_sound_slots_with. *)
Definition schedule_stored_type_sound_slots_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    block_fields_of_one_kind (graph_of_facts F) ->
    function_slots_mutual (graph_of_facts F) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_changed (graph_of_facts F) (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      statics statics' ->
    static_sets_whole_unchanged (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxing.check_dominated T dominated = true ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses F T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields F T dominated to_unbox
              e))
    = true ->
    reprs_of_sets (graph_of_facts F)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e) ->
    type_in_fragment_with true valuation t ->
    rebuilt_changed (graph_of_facts F) (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      v n v' ->
    metadata_at (solution_of_tables T) m n ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context F T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local F
                  T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local F T
            dominated to_unbox tcr e)
         fuel m t).

Definition schedule_stored_type_sound_slots_statement : Prop :=
  schedule_stored_type_sound_slots_with all_fixes.

Definition schedule_stored_type_sound_slots_landed_statement : Prop :=
  schedule_stored_type_sound_slots_with landed_fixes.

(* FlambdaReaperTypesSpec.rewrite_static_type_sound_with. *)
Definition schedule_static_type_sound_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_static_changed (graph_of_facts F) (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      statics statics' ->
    static_sets_whole_unchanged (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    reprs_of_sets (graph_of_facts F)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e) ->
    reprs_without_slots
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e) ->
    type_in_fragment_with true valuation t ->
    rebuilt_static_changed (graph_of_facts F) (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      v n v' ->
    metadata_at (solution_of_tables T) m n ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context F T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local F
                  T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local F T
            dominated to_unbox tcr e)
         fuel m t).

Definition schedule_static_type_sound_statement : Prop :=
  schedule_static_type_sound_with all_fixes.

Definition schedule_static_type_sound_landed_statement : Prop :=
  schedule_static_type_sound_with landed_fixes.

(* FlambdaReaperTypesSpec.rewrite_static_type_sound_slots_with. *)
Definition schedule_static_type_sound_slots_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    block_fields_of_one_kind (graph_of_facts F) ->
    function_slots_mutual (graph_of_facts F) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_static_changed (graph_of_facts F) (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      statics statics' ->
    static_sets_whole_unchanged (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxing.check_dominated T dominated = true ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses F T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields F T dominated to_unbox
              e))
    = true ->
    reprs_of_sets (graph_of_facts F)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e) ->
    type_in_fragment_with true valuation t ->
    rebuilt_static_changed (graph_of_facts F) (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      v n v' ->
    metadata_at (solution_of_tables T) m n ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context F T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local F
                  T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local F T
            dominated to_unbox tcr e)
         fuel m t).

Definition schedule_static_type_sound_slots_statement : Prop :=
  schedule_static_type_sound_slots_with all_fixes.

Definition schedule_static_type_sound_slots_landed_statement : Prop :=
  schedule_static_type_sound_slots_with landed_fixes.
