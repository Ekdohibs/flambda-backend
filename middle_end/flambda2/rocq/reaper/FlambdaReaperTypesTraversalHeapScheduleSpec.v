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

(* The statements of FlambdaReaperTypesTraversalHeapSpec.v that take a
   least solution, for the tables of the compiler's schedule
   (FlambdaReaperScheduleSpec.schedule_solution, and
   FlambdaReaperScheduleLocalSpec.schedule_solution_local for the fix of
   local fields) in place of a least solution.

   This file is to be reviewed: the statements, each a copy of the
   statement of FlambdaReaperTypesTraversalHeapSpec.v named before it, of
   its name with [schedule_] before it and without [type_]
   ([unaliased_unboxed_result_sound_heap_local_landed_statement] is
   [schedule_unaliased_unboxed_result_heap_local_landed_statement]), with
   [schedule_solution] in place of [least_solution] and
   [schedule_solution_local] in place of [least_solution_local]. The
   proofs are FlambdaReaperTypesTraversalHeapScheduleProofs.v, which
   needs no review.

   The proofs are those of FlambdaReaperTypesTraversalHeapProofs.v, which
   pass the solution through to the statements without the heap: those
   for the tables of the schedule are
   FlambdaReaperTypesScheduleChangedSpec.v,
   FlambdaReaperTypesScheduleUnboxedSpec.v and
   FlambdaReaperTypesTraversalScheduleSpec.v; those of the runs of the
   unit rebuilt with local unboxing
   ([unbox_types_end_to_end_heap_statement] and its forms) go through
   FlambdaReaperTypesHeapScheduleSpec.v. Where the name so made is too
   long, [types_] is left out of it too
   ([schedule_unaliased_unbox_end_to_end_heap_landed_statement]), and
   [unaliased_unbox_end_to_end_heap_local_landed_statement] is
   [schedule_unaliased_unbox_heap_local_landed_statement]. Nothing is
   found false. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaPrimitiveSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperRebuild FlambdaReaperFlowSpec
  FlambdaReaperLeastSpec FlambdaReaperLocalFields FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperTypesTermSpec
  FlambdaReaperTypesHeapSpec FlambdaReaperTypesTraversalSpec
  FlambdaReaperTypesTraversalHeapSpec FlambdaReaperScheduleSpec
  FlambdaReaperScheduleLocalSpec.
From OxCamlFlambda2 Require FlambdaReaperRebuildSpec FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesHeapSpec FlambdaReaperLeast
  FlambdaReaperCallingConventions.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeMeaningSpec FlambdaTypingEnv FlambdaTypingEnvSpec.
Import ListNotations.

(* FlambdaReaperTypesTraversalHeapSpec.
   rewrite_changed_type_sound_slots_heap_with. *)
Definition schedule_rewrite_changed_sound_slots_heap_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (β : location -> location -> Prop)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (n : node)
    (v v_mid v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    block_fields_of_one_kind (graph_of_facts F) ->
    function_slots_mutual (graph_of_facts F) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_heap (graph_of_facts F) (solution_of_tables T) β statics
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
    rebuilt_value_heap (graph_of_facts F) (solution_of_tables T) β v n
      v_mid ->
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

Definition schedule_rewrite_changed_sound_slots_heap_statement : Prop :=
  schedule_rewrite_changed_sound_slots_heap_with all_fixes.

Definition schedule_rewrite_changed_sound_slots_heap_landed_statement : Prop :=
  schedule_rewrite_changed_sound_slots_heap_with landed_fixes.

(* FlambdaReaperTypesTraversalHeapSpec.unboxed_result_type_sound_heap_with. *)
Definition schedule_unboxed_result_sound_heap_with (local loose : bool)
    (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (β : location -> location -> Prop)
    (code_var type_var : variable)
    (fields : FlambdaReaperUnboxing.unboxed_fields) (v v_mid : value)
    (ws : list value),
    (if local then schedule_solution_local is_local F T
     else schedule_solution is_local F T) ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    block_fields_of_one_kind (graph_of_facts F) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_heap (graph_of_facts F) (solution_of_tables T) β statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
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
    rebuilt_value_heap (graph_of_facts F) (solution_of_tables T) β v
      (Node_variable code_var) v_mid ->
    unboxed_values fields v_mid ws ->
    Forall2 (type_satisfied statics' valuation') ws
      (rewrite_unboxed_result_type fx (plain_context is_local F T sets) tenv
         (FlambdaReaperUnboxing.bound_code_my_closures e) canon code_var
         type_var fields).

Definition schedule_rewrite_unboxed_result_sound_heap_statement : Prop :=
  schedule_unboxed_result_sound_heap_with false false all_fixes.

Definition schedule_rewrite_unboxed_result_sound_heap_landed_statement : Prop :=
  schedule_unboxed_result_sound_heap_with false false landed_fixes.

Definition schedule_rewrite_unaliased_unboxed_result_sound_heap_statement : Prop
  :=
  schedule_unboxed_result_sound_heap_with false true all_fixes.

Definition schedule_unaliased_unboxed_result_sound_heap_landed_statement : Prop
  :=
  schedule_unboxed_result_sound_heap_with false true landed_fixes.

Definition schedule_rewrite_unboxed_result_sound_heap_local_statement : Prop :=
  schedule_unboxed_result_sound_heap_with true false all_fixes.

Definition schedule_unboxed_result_sound_heap_local_landed_statement : Prop :=
  schedule_unboxed_result_sound_heap_with true false landed_fixes.

Definition schedule_unaliased_unboxed_result_sound_heap_local_statement : Prop
  :=
  schedule_unboxed_result_sound_heap_with true true all_fixes.

Definition schedule_unaliased_unboxed_result_heap_local_landed_statement : Prop
  :=
  schedule_unboxed_result_sound_heap_with true true landed_fixes.

(* FlambdaReaperTypesTraversalHeapSpec.
   rewrite_changed_type_sound_traversal_heap_with. *)
Definition schedule_rewrite_changed_sound_traversal_heap_with (fx : fixes)
    : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (β : location -> location -> Prop)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (n : node)
    (v v_mid v' : value),
    in_heap_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    block_fields_of_one_kind (graph_of_facts (traverse_unit Auto u e)) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) β statics statics' ->
    static_sets_whole (solution_of_tables T) statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxing.check_dominated T dominated = true ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses
      (traverse_unit Auto u e) T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit Auto u e) T dominated to_unbox e))
    = true ->
    changed_unstored (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e) ->
    changed_closures_one_allocation (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) tcr ->
    type_in_fragment_with true valuation t ->
    closure_in_set statics v <> None ->
    rebuilt_value_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) β v n v_mid ->
    metadata_at (solution_of_tables T) m n ->
    changed_at (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      n v_mid v' ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context (traverse_unit Auto u e) T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local
                  (traverse_unit Auto u e) T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local
            (traverse_unit Auto u e) T dominated to_unbox tcr e)
         fuel m t).

Definition schedule_rewrite_changed_sound_traversal_heap_statement : Prop :=
  schedule_rewrite_changed_sound_traversal_heap_with all_fixes.

Definition schedule_rewrite_changed_sound_traversal_heap_landed_statement : Prop
  :=
  schedule_rewrite_changed_sound_traversal_heap_with landed_fixes.

(* FlambdaReaperTypesTraversalHeapSpec.
   changed_type_sound_traversal_heap_with. *)
Definition schedule_changed_sound_traversal_heap_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (β : location -> location -> Prop)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (n : node)
    (v v_mid v' : value),
    in_heap_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) β statics statics' ->
    static_sets_whole (solution_of_tables T) statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxing.check_dominated T dominated = true ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses
      (traverse_unit Auto u e) T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit Auto u e) T dominated to_unbox e))
    = true ->
    changed_unstored (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e) ->
    closures_unaliased (graph_of_facts (traverse_unit Auto u e)) ->
    type_in_fragment_with true valuation t ->
    closure_in_set statics v <> None ->
    rebuilt_value_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) β v n v_mid ->
    metadata_at (solution_of_tables T) m n ->
    changed_at (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      n v_mid v' ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context (traverse_unit Auto u e) T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local
                  (traverse_unit Auto u e) T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local
            (traverse_unit Auto u e) T dominated to_unbox tcr e)
         fuel m t).

Definition schedule_changed_sound_traversal_heap_statement : Prop :=
  schedule_changed_sound_traversal_heap_with all_fixes.

Definition schedule_changed_sound_traversal_heap_landed_statement : Prop :=
  schedule_changed_sound_traversal_heap_with landed_fixes.

(* FlambdaReaperTypesTraversalHeapSpec.changed_type_sound_full_heap_with. *)
Definition schedule_changed_sound_full_heap_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (β : location -> location -> Prop)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (n : node)
    (v v_mid v' : value),
    in_heap_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) β statics statics' ->
    static_sets_whole (solution_of_tables T) statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxing.check_dominated T dominated = true ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses
      (traverse_unit Auto u e) T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit Auto u e) T dominated to_unbox e))
    = true ->
    changed_unstored (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e) ->
    type_in_fragment_with true valuation t ->
    closure_in_set statics v <> None ->
    rebuilt_value_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) β v n v_mid ->
    metadata_at (solution_of_tables T) m n ->
    changed_at (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      n v_mid v' ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context (traverse_unit Auto u e) T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local
                  (traverse_unit Auto u e) T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local
            (traverse_unit Auto u e) T dominated to_unbox tcr e)
         fuel m t).

Definition schedule_changed_sound_full_heap_statement : Prop :=
  schedule_changed_sound_full_heap_with all_fixes.

Definition schedule_changed_sound_full_heap_landed_statement : Prop :=
  schedule_changed_sound_full_heap_with landed_fixes.

(* FlambdaReaperTypesTraversalHeapSpec.
   rewrite_stored_type_sound_slots_heap_with. *)
Definition schedule_rewrite_stored_sound_slots_heap_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (β : location -> location -> Prop)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (n : node)
    (v v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    block_fields_of_one_kind (graph_of_facts F) ->
    function_slots_mutual (graph_of_facts F) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_changed_heap (graph_of_facts F) (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      β statics statics' ->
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
    rebuilt_changed_heap (graph_of_facts F) (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      β v n v' ->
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

Definition schedule_rewrite_stored_sound_slots_heap_statement : Prop :=
  schedule_rewrite_stored_sound_slots_heap_with all_fixes.

Definition schedule_rewrite_stored_sound_slots_heap_landed_statement : Prop :=
  schedule_rewrite_stored_sound_slots_heap_with landed_fixes.

(* FlambdaReaperTypesTraversalHeapSpec.
   rewrite_stored_type_sound_traversal_heap_with. *)
Definition schedule_rewrite_stored_sound_traversal_heap_with
    (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (β : location -> location -> Prop)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (n : node)
    (v v' : value),
    in_heap_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    block_fields_of_one_kind (graph_of_facts (traverse_unit Auto u e)) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_changed_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      β statics statics' ->
    static_sets_whole_unchanged (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxing.check_dominated T dominated = true ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses
      (traverse_unit Auto u e) T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit Auto u e) T dominated to_unbox e))
    = true ->
    changed_closures_one_allocation (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) tcr ->
    type_in_fragment_with true valuation t ->
    rebuilt_changed_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      β v n v' ->
    metadata_at (solution_of_tables T) m n ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context (traverse_unit Auto u e) T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local
                  (traverse_unit Auto u e) T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local
            (traverse_unit Auto u e) T dominated to_unbox tcr e)
         fuel m t).

Definition schedule_rewrite_stored_sound_traversal_heap_statement : Prop :=
  schedule_rewrite_stored_sound_traversal_heap_with all_fixes.

Definition schedule_rewrite_stored_sound_traversal_heap_landed_statement : Prop
  :=
  schedule_rewrite_stored_sound_traversal_heap_with landed_fixes.

(* FlambdaReaperTypesTraversalHeapSpec.stored_type_sound_traversal_heap_with. *)
Definition schedule_stored_sound_traversal_heap_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (β : location -> location -> Prop)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (n : node)
    (v v' : value),
    in_heap_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_changed_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      β statics statics' ->
    static_sets_whole_unchanged (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxing.check_dominated T dominated = true ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses
      (traverse_unit Auto u e) T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit Auto u e) T dominated to_unbox e))
    = true ->
    closures_unaliased (graph_of_facts (traverse_unit Auto u e)) ->
    type_in_fragment_with true valuation t ->
    rebuilt_changed_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      β v n v' ->
    metadata_at (solution_of_tables T) m n ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context (traverse_unit Auto u e) T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local
                  (traverse_unit Auto u e) T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local
            (traverse_unit Auto u e) T dominated to_unbox tcr e)
         fuel m t).

Definition schedule_stored_sound_traversal_heap_statement : Prop :=
  schedule_stored_sound_traversal_heap_with all_fixes.

Definition schedule_stored_sound_traversal_heap_landed_statement : Prop :=
  schedule_stored_sound_traversal_heap_with landed_fixes.

(* FlambdaReaperTypesTraversalHeapSpec.stored_type_sound_full_heap_with. *)
Definition schedule_stored_sound_full_heap_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (β : location -> location -> Prop)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (n : node)
    (v v' : value),
    in_heap_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_changed_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      β statics statics' ->
    static_sets_whole_unchanged (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxing.check_dominated T dominated = true ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses
      (traverse_unit Auto u e) T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit Auto u e) T dominated to_unbox e))
    = true ->
    type_in_fragment_with true valuation t ->
    rebuilt_changed_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      β v n v' ->
    metadata_at (solution_of_tables T) m n ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context (traverse_unit Auto u e) T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local
                  (traverse_unit Auto u e) T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local
            (traverse_unit Auto u e) T dominated to_unbox tcr e)
         fuel m t).

Definition schedule_stored_sound_full_heap_statement : Prop :=
  schedule_stored_sound_full_heap_with all_fixes.

Definition schedule_stored_sound_full_heap_landed_statement : Prop :=
  schedule_stored_sound_full_heap_with landed_fixes.

(* FlambdaReaperTypesTraversalHeapSpec.
   rewrite_static_type_sound_slots_heap_with. *)
Definition schedule_rewrite_static_sound_slots_heap_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (β : location -> location -> Prop)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (n : node)
    (v v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    block_fields_of_one_kind (graph_of_facts F) ->
    function_slots_mutual (graph_of_facts F) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_static_changed_heap (graph_of_facts F)
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      β statics statics' ->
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
    rebuilt_static_changed_heap (graph_of_facts F) (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e)
      β v n v' ->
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

Definition schedule_rewrite_static_sound_slots_heap_statement : Prop :=
  schedule_rewrite_static_sound_slots_heap_with all_fixes.

Definition schedule_rewrite_static_sound_slots_heap_landed_statement : Prop :=
  schedule_rewrite_static_sound_slots_heap_with landed_fixes.

(* FlambdaReaperTypesTraversalHeapSpec.
   rewrite_static_type_sound_traversal_heap_with. *)
Definition schedule_rewrite_static_sound_traversal_heap_with
    (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (β : location -> location -> Prop)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (n : node)
    (v v' : value),
    in_heap_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    block_fields_of_one_kind (graph_of_facts (traverse_unit Auto u e)) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_static_changed_heap
      (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      β statics statics' ->
    static_sets_whole_unchanged (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxing.check_dominated T dominated = true ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses
      (traverse_unit Auto u e) T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit Auto u e) T dominated to_unbox e))
    = true ->
    changed_closures_one_allocation (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) tcr ->
    type_in_fragment_with true valuation t ->
    rebuilt_static_changed_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      β v n v' ->
    metadata_at (solution_of_tables T) m n ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context (traverse_unit Auto u e) T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local
                  (traverse_unit Auto u e) T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local
            (traverse_unit Auto u e) T dominated to_unbox tcr e)
         fuel m t).

Definition schedule_rewrite_static_sound_traversal_heap_statement : Prop :=
  schedule_rewrite_static_sound_traversal_heap_with all_fixes.

Definition schedule_rewrite_static_sound_traversal_heap_landed_statement : Prop
  :=
  schedule_rewrite_static_sound_traversal_heap_with landed_fixes.

(* FlambdaReaperTypesTraversalHeapSpec.static_type_sound_traversal_heap_with. *)
Definition schedule_static_sound_traversal_heap_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (β : location -> location -> Prop)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (n : node)
    (v v' : value),
    in_heap_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_static_changed_heap
      (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      β statics statics' ->
    static_sets_whole_unchanged (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxing.check_dominated T dominated = true ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses
      (traverse_unit Auto u e) T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit Auto u e) T dominated to_unbox e))
    = true ->
    closures_unaliased (graph_of_facts (traverse_unit Auto u e)) ->
    type_in_fragment_with true valuation t ->
    rebuilt_static_changed_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      β v n v' ->
    metadata_at (solution_of_tables T) m n ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context (traverse_unit Auto u e) T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local
                  (traverse_unit Auto u e) T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local
            (traverse_unit Auto u e) T dominated to_unbox tcr e)
         fuel m t).

Definition schedule_static_sound_traversal_heap_statement : Prop :=
  schedule_static_sound_traversal_heap_with all_fixes.

Definition schedule_static_sound_traversal_heap_landed_statement : Prop :=
  schedule_static_sound_traversal_heap_with landed_fixes.

(* FlambdaReaperTypesTraversalHeapSpec.static_type_sound_full_heap_with. *)
Definition schedule_static_sound_full_heap_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (β : location -> location -> Prop)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (n : node)
    (v v' : value),
    in_heap_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_static_changed_heap
      (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      β statics statics' ->
    static_sets_whole_unchanged (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      statics statics' ->
    copies_valued tenv canon valuation valuation' ->
    FlambdaReaperUnboxing.check_dominated T dominated = true ->
    FlambdaReaperUnboxingRefinesCallsSpec.check_unboxed_uses
      (traverse_unit Auto u e) T
      (fst (FlambdaReaperUnboxing.unit_unboxed_fields
              (traverse_unit Auto u e) T dominated to_unbox e))
    = true ->
    type_in_fragment_with true valuation t ->
    rebuilt_static_changed_heap (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      β v n v' ->
    metadata_at (solution_of_tables T) m n ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary_u fx
         (Rewrite_context (traverse_unit Auto u e) T is_local sets
            (map fst
               (FlambdaReaperUnboxing.unit_changed_representations is_local
                  (traverse_unit Auto u e) T dominated to_unbox tcr e)))
         tenv canon (FlambdaReaperUnboxing.bound_code_my_closures e)
         (FlambdaReaperUnboxing.unit_changed_representations is_local
            (traverse_unit Auto u e) T dominated to_unbox tcr e)
         fuel m t).

Definition schedule_static_sound_full_heap_statement : Prop :=
  schedule_static_sound_full_heap_with all_fixes.

Definition schedule_static_sound_full_heap_landed_statement : Prop :=
  schedule_static_sound_full_heap_with landed_fixes.

(* FlambdaReaperTypesTraversalHeapSpec.
   schedule_unbox_types_end_to_end_heap_with. *)
Definition schedule_unbox_types_end_to_end_heap_with (local loose : bool)
    (fx : fixes) : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (code_deps : finite_map code_dep)
    (dominated : list (node * node)) (to_unbox : list node)
    (preserve_direct_calls : bool) (sets : list set_of_closures)
    (tenv : Typing_env.t) (canon : canon_fn) (valuation valuation' : env)
    (n : nat) (s : state) (k : continuation) (vs : list value) (hp : heap)
    (rd : read_record) (sym : symbol)
    (allocated : statically_allocated_value),
    is_local_slots_only is_local ->
    (if local then schedule_solution_local is_local (traverse_unit flag u e) T
     else
       schedule_solution is_local (traverse_unit flag u e) T
       ∧ ((∀ f : field, is_local f = false) ∨ projection_free e = true)) ->
    in_heap_fragment e = true ->
    FlambdaReaperRebuildSpec.any_kind_arguments e = true ->
    FlambdaReaperRebuildSpec.results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    FlambdaReaperRebuildSpec.exits_one_value u e = true ->
    variables_bound_once e = true ->
    unit_of_values e = true ->
    sets_of_graph (graph_of_facts (traverse_unit flag u e)) sets ->
    FlambdaReaperUnboxingRefinesSpec.local_unboxing (traverse_unit flag u e)
      T dominated to_unbox e
    = true ->
    FlambdaReaperUnboxingRefinesSpec.check_unboxed_reads
      (traverse_unit flag u e) T dominated to_unbox
    = true ->
    run n (State e [] [] empty_static_env empty_heap no_reads) = Step s ->
    step s = Exit k vs hp rd ->
    typing_env_satisfied_strictly (state_statics s) valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    copies_valued tenv canon valuation valuation' ->
    lookup sym (static_values (state_statics s)) = Some allocated ->
    ∃ (m : nat) (t : state) (vs' : list value) (hp' : heap)
      (rd' : read_record),
      run m
        (State
           (FlambdaReaperUnboxing.rebuild_unit_unbox (traverse_unit flag u e)
              T cannot_change code_deps dominated to_unbox
              preserve_direct_calls e)
           [] [] empty_static_env empty_heap no_reads)
      = Step t
      ∧ step t = Exit k vs' hp' rd'
      ∧ FlambdaReaperRebuildSpec.exits_observed_equal vs hp vs' hp'
      ∧ type_satisfied (state_statics t) valuation' (Value_symbol sym)
          (rewrite_symbol_type fx
             (plain_context is_local (traverse_unit flag u e) T sets) tenv
             canon sym).

Definition schedule_unbox_types_end_to_end_heap_statement : Prop :=
  schedule_unbox_types_end_to_end_heap_with false false all_fixes.

Definition schedule_unbox_types_end_to_end_heap_landed_statement : Prop :=
  schedule_unbox_types_end_to_end_heap_with false false landed_fixes.

Definition schedule_unaliased_unbox_types_end_to_end_heap_statement : Prop :=
  schedule_unbox_types_end_to_end_heap_with false true all_fixes.

Definition schedule_unaliased_unbox_end_to_end_heap_landed_statement : Prop :=
  schedule_unbox_types_end_to_end_heap_with false true landed_fixes.

Definition schedule_unbox_types_end_to_end_heap_local_statement : Prop :=
  schedule_unbox_types_end_to_end_heap_with true false all_fixes.

Definition schedule_unbox_types_end_to_end_heap_local_landed_statement : Prop :=
  schedule_unbox_types_end_to_end_heap_with true false landed_fixes.

Definition schedule_unaliased_unbox_types_end_to_end_heap_local_statement : Prop
  :=
  schedule_unbox_types_end_to_end_heap_with true true all_fixes.

Definition schedule_unaliased_unbox_heap_local_landed_statement : Prop :=
  schedule_unbox_types_end_to_end_heap_with true true landed_fixes.
