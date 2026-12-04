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

(* The statements of FlambdaReaperTypesTraversalSpec.v and of
   FlambdaReaperTypesTraversalUnaliasedSpec.v that take a least solution,
   for the tables of the compiler's schedule
   (FlambdaReaperScheduleSpec.schedule_solution) in place of it.

   This file is to be reviewed: the statements, each a copy of the
   statement of FlambdaReaperTypesTraversalSpec.v or
   FlambdaReaperTypesTraversalUnaliasedSpec.v named before it, of its
   name with [schedule_] before it, with [schedule_solution] in place of
   [least_solution]. The proofs are
   FlambdaReaperTypesTraversalScheduleProofs.v, which needs no review.

   [reprs_of_sets_derived_statement] reads of the solution that it is
   closed. [changed_closures_one_allocation_unaliased_statement] reads
   that the rules derive its tuples: those of the schedule are derived
   with any guard, from which the closures of a graph whose closures are
   unaliased have one allocation point all the same. The others follow
   from these, from the statements of
   FlambdaReaperTypesScheduleChangedSpec.v and from
   [closures_unaliased_traversal_statement] of
   FlambdaReaperTypesTraversalUnaliasedSpec.v. Nothing is found false. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaPrimitiveSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperRebuild FlambdaReaperFlowSpec
  FlambdaReaperLeastSpec FlambdaReaperLocalFields FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperTypesTraversalSpec
  FlambdaReaperScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperUnboxing FlambdaReaperUnboxingSpec
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperLeast
  FlambdaReaperCallingConventions.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeMeaningSpec FlambdaBindingTime FlambdaTypingEnv
  FlambdaTypingEnvSpec.
Import ListNotations.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* FlambdaReaperTypesTraversalSpec.reprs_of_sets_derived_statement. *)
Definition schedule_reprs_of_sets_derived_statement : Prop :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (dominated : list (node * node)) (to_unbox tcr : list node) (e : expr),
    schedule_solution is_local F T ->
    function_slots_of_sets (graph_of_facts F) ->
    function_slots_mutual (graph_of_facts F) ->
    FlambdaReaperUnboxing.check_dominated T dominated = true ->
    changed_closures_one_allocation (graph_of_facts F) (solution_of_tables T)
      tcr ->
    reprs_of_sets (graph_of_facts F)
      (FlambdaReaperUnboxing.unit_changed_representations is_local F T
         dominated to_unbox tcr e).

(* FlambdaReaperTypesTraversalSpec.
   changed_closures_one_allocation_unaliased_statement. *)
Definition schedule_changed_closures_one_allocation_unaliased_statement : Prop
  :=
  ∀ (is_local : field -> bool) (F : facts) (T : tables) (tcr : list node),
    schedule_solution is_local F T ->
    function_slots_of_sets (graph_of_facts F) ->
    function_slots_mutual (graph_of_facts F) ->
    closures_unaliased (graph_of_facts F) ->
    changed_closures_one_allocation (graph_of_facts F) (solution_of_tables T)
      tcr.

(* FlambdaReaperTypesTraversalSpec.rewrite_changed_type_sound_traversal_with. *)
Definition schedule_rewrite_changed_type_sound_traversal_with (fx : fixes)
  : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v_mid v' : value),
    in_flow_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    block_fields_of_one_kind (graph_of_facts (traverse_unit Auto u e)) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) statics statics' ->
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
    rebuilt_value (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) v n v_mid ->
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

Definition schedule_rewrite_changed_type_sound_traversal_statement : Prop :=
  schedule_rewrite_changed_type_sound_traversal_with all_fixes.

Definition schedule_rewrite_changed_type_sound_traversal_landed_statement : Prop
  :=
  schedule_rewrite_changed_type_sound_traversal_with landed_fixes.

(* FlambdaReaperTypesTraversalSpec.changed_type_sound_traversal_with. *)
Definition schedule_changed_type_sound_traversal_with (fx : fixes)
  : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v_mid v' : value),
    in_flow_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) statics statics' ->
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
    rebuilt_value (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) v n v_mid ->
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

Definition schedule_changed_type_sound_traversal_statement : Prop :=
  schedule_changed_type_sound_traversal_with all_fixes.

Definition schedule_changed_type_sound_traversal_landed_statement : Prop
  :=
  schedule_changed_type_sound_traversal_with landed_fixes.

(* FlambdaReaperTypesTraversalSpec.rewrite_stored_type_sound_traversal_with. *)
Definition schedule_rewrite_stored_type_sound_traversal_with (fx : fixes)
  : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v' : value),
    in_flow_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    block_fields_of_one_kind (graph_of_facts (traverse_unit Auto u e)) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_changed (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      statics statics' ->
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
    rebuilt_changed (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      v n v' ->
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

Definition schedule_rewrite_stored_type_sound_traversal_statement : Prop :=
  schedule_rewrite_stored_type_sound_traversal_with all_fixes.

Definition schedule_rewrite_stored_type_sound_traversal_landed_statement : Prop
  :=
  schedule_rewrite_stored_type_sound_traversal_with landed_fixes.

(* FlambdaReaperTypesTraversalSpec.stored_type_sound_traversal_with. *)
Definition schedule_stored_type_sound_traversal_with (fx : fixes)
  : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v' : value),
    in_flow_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_changed (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      statics statics' ->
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
    rebuilt_changed (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      v n v' ->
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

Definition schedule_stored_type_sound_traversal_statement : Prop :=
  schedule_stored_type_sound_traversal_with all_fixes.

Definition schedule_stored_type_sound_traversal_landed_statement : Prop
  :=
  schedule_stored_type_sound_traversal_with landed_fixes.

(* FlambdaReaperTypesTraversalSpec.rewrite_static_type_sound_traversal_with. *)
Definition schedule_rewrite_static_type_sound_traversal_with (fx : fixes)
  : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v' : value),
    in_flow_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    block_fields_of_one_kind (graph_of_facts (traverse_unit Auto u e)) ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_static_changed (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      statics statics' ->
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
    rebuilt_static_changed (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      v n v' ->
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

Definition schedule_rewrite_static_type_sound_traversal_statement : Prop :=
  schedule_rewrite_static_type_sound_traversal_with all_fixes.

Definition schedule_rewrite_static_type_sound_traversal_landed_statement : Prop
  :=
  schedule_rewrite_static_type_sound_traversal_with landed_fixes.

(* FlambdaReaperTypesTraversalSpec.static_type_sound_traversal_with. *)
Definition schedule_static_type_sound_traversal_with (fx : fixes)
  : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v' : value),
    in_flow_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_static_changed (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      statics statics' ->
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
    rebuilt_static_changed (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      v n v' ->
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

Definition schedule_static_type_sound_traversal_statement : Prop :=
  schedule_static_type_sound_traversal_with all_fixes.

Definition schedule_static_type_sound_traversal_landed_statement : Prop
  :=
  schedule_static_type_sound_traversal_with landed_fixes.

(* FlambdaReaperTypesTraversalUnaliasedSpec.changed_type_sound_full_with. *)
Definition schedule_changed_type_sound_full_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v_mid v' : value),
    in_flow_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) statics statics' ->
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
    rebuilt_value (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T) v n v_mid ->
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

Definition schedule_changed_type_sound_full_statement : Prop :=
  schedule_changed_type_sound_full_with all_fixes.

Definition schedule_changed_type_sound_full_landed_statement : Prop :=
  schedule_changed_type_sound_full_with landed_fixes.

(* FlambdaReaperTypesTraversalUnaliasedSpec.stored_type_sound_full_with. *)
Definition schedule_stored_type_sound_full_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v' : value),
    in_flow_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_changed (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      statics statics' ->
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
    rebuilt_changed (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      v n v' ->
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

Definition schedule_stored_type_sound_full_statement : Prop :=
  schedule_stored_type_sound_full_with all_fixes.

Definition schedule_stored_type_sound_full_landed_statement : Prop :=
  schedule_stored_type_sound_full_with landed_fixes.

(* FlambdaReaperTypesTraversalUnaliasedSpec.static_type_sound_full_with. *)
Definition schedule_static_type_sound_full_with (fx : fixes) : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (T : tables)
    (sets : list set_of_closures) (dominated : list (node * node))
    (to_unbox tcr : list node) (e : expr) (tenv : Typing_env.t)
    (canon : canon_fn) (statics statics' : static_env)
    (valuation valuation' : env) (fuel : nat) (m : rewrite_metadata)
    (t : flambda_type) (n : node) (v v' : value),
    in_flow_fragment e = true -> well_formed_unit u e = true ->
    variables_bound_once e = true ->
    schedule_solution is_local (traverse_unit Auto u e) T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts (traverse_unit Auto u e)) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with true valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt_static_changed (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      statics statics' ->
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
    rebuilt_static_changed (graph_of_facts (traverse_unit Auto u e))
      (solution_of_tables T)
      (FlambdaReaperUnboxing.unit_changed_representations is_local
         (traverse_unit Auto u e) T dominated to_unbox tcr e)
      v n v' ->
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

Definition schedule_static_type_sound_full_statement : Prop :=
  schedule_static_type_sound_full_with all_fixes.

Definition schedule_static_type_sound_full_landed_statement : Prop :=
  schedule_static_type_sound_full_with landed_fixes.
