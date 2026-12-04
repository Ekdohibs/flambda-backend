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

(* The position map of FlambdaReaperUnboxingRefinesWithin14Spec.v built
   rather than given: from the code whose calling convention the first
   rebuild changes, the parameters that it keeps, and the witnesses that
   the witness of known arity of the code reaches in the unit's tables.

   This file is to be reviewed: [kept_of_change], [witness_may_change],
   [changed_witnesses], [reached_positions], [witness_nodes],
   [reached_position_map], [cc_position_map],
   [argument_witnesses_called], [parameter_witnesses_sourced], the
   statements and the example. The proofs are in
   FlambdaReaperUnboxingRefinesWithin15Proofs.v, which needs no review.

   The map. Code whose calling convention the first rebuild changes
   ([unit_calling_convention_changes]) keeps the parameters that
   [kept_of_change] says; the [j]-th kept one, at position [j] in the
   first rebuilt unit, is at the position [kept_positions] gives in the
   unit. Its witness of known arity in the unit ([changed_witnesses]) is
   one that the six rules of [cannot_change_witness_calling_convention]
   do not reach where it has a use ([witness_may_change]): where the
   table [cannot_change] is closed, the witness of every code out of it
   ([changed_witness_may_change_statement]). A witness node of the first
   rebuilt unit (a node given an argument or a parameter) is moved by the
   kept parameters of the first such code whose witness is a source, in
   the unit's tables, of its node in the unit ([reached_positions]): the
   witness itself, and the call witnesses of its calls, which the rules
   alias to it. [cc_position_map] is that map for the code deps of the
   unit and the facts of its first rebuilt unit.

   Why the tables and not the apply deps of the first rebuilt unit:
   [moved_positions_ok] asks the moves to agree at every argument and
   parameter that the rules match in the tables pulled from the unit's,
   whatever call gave the argument; the tables say which those are.

   - [reached_positions_ok_statement]: in least tables of the unit, where
     every node given an argument reads its code id into a node with a
     use ([argument_witnesses_called]: the call witnesses of the
     traversal) and every node given a parameter has a source
     ([parameter_witnesses_sourced]: the witnesses of code, whose code id
     is a source), the map built from witnesses that
     [witness_may_change] accepts meets [moved_positions_ok] wherever the
     facts of the first rebuilt unit with their positions moved by it pass
     [analysis_within_read]: they pass [analysis_within_pos].
   - [traverse_arguments_called_statement]: with the flag [Auto], every
     unit meets [argument_witnesses_called] in tables closed under the
     rules; [traverse_parameters_sourced_statement]: with every flag,
     every unit meets [parameter_witnesses_sourced] in such tables.
   - [changed_witness_may_change_statement]: a witness that gives the code
     id of code out of a table [cannot_change] closed under the rules
     ([check_cc_closed]) passes [witness_may_change].
   - [cc_positions_within_statement]: [reached_positions_ok_statement]
     for [cc_position_map].
   - [cc_positions_plain_statement]: with every code of the unit in
     [cannot_change], as in the plain class, [cc_position_map] moves no
     position, and [analysis_within_pos] with it is
     [analysis_within_read].
   - The six statements of FlambdaReaperUnboxingRefinesWithin14Spec.v with
     the map computed: [cc_positions_flow3_refines_cc_statement],
     [cc_positions_flow3_observably_local_statement],
     [cc_positions_flow3_refines_observably_statement],
     [cc_positions_never_refines_cc_statement],
     [cc_positions_never_observably_local_statement] and
     [cc_positions_never_refines_observably_statement].
   - [cc_positions_auto_refines_observably_statement]:
     [cc_positions_flow3_refines_observably_statement] with the flag
     [Auto], whose two premises on witnesses hold of every unit.
   - [cc_positions_example_statement]: the unit of
     [cc_leading_refines_example_statement] ([CcLeadingRefines]) meets the
     premises of [cc_positions_flow3_refines_observably_statement]; the
     map computed moves the positions as [CcLeadingRefines.pm] does. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec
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
  FlambdaReaperUnboxingRefinesWithin9Spec
  FlambdaReaperUnboxingRefinesWithin13CcSpec
  FlambdaReaperUnboxingRefinesWithin14Spec.
From OxCamlFlambda2 Require FlambdaReaperCallingConventionsSpec
  FlambdaReaperNeverReturnsSpec.
Import ListNotations.

(* ======================================================================== *)
(* The map                                                                  *)
(* ======================================================================== *)

(* The parameters that a change of calling convention keeps ([true]) or
   deletes, one for each parameter of the code, if the code changes. *)
Definition kept_of_change (change : calling_convention_change)
    : option (list bool) :=
  match change with
  | Changing_calling_convention params_decisions _ =>
    Some (map is_kept params_decisions)
  | Not_changing_calling_convention => None
  end.

(* The six rules of [cannot_change_witness_calling_convention] do not
   reach [k] where it has a use. *)
Definition witness_may_change (F : facts) (T : tables) (k : node) : bool :=
  negb (s_has_usage (solution_of_tables T) k
        && cannot_change_witness_calling_convention F T k).

(* The witness of known arity of each code of the unit [e] whose calling
   convention the first rebuild changes, with the parameters it keeps,
   where [witness_may_change] accepts it. *)
Definition changed_witnesses (F : facts) (T : tables)
    (cannot_change : list node) (cds : finite_map code_dep) (e : expr)
    : list (node * list bool) :=
  flat_map
    (fun '(id, change) =>
       match kept_of_change change, lookup id cds with
       | Some keep, Some cd =>
         if witness_may_change F T (cd_known_arity_call_witness cd)
         then [(cd_known_arity_call_witness cd, keep)]
         else []
       | _, _ => []
       end)
    (unit_calling_convention_changes T cannot_change cds e).

(* The moves of a node [x] of the unit: those of the kept parameters of
   the first witness of [K] that is a source of [x] in the tables, none
   if there is none. *)
Definition reached_positions (T : tables) (K : list (node * list bool))
    (x : node) : list (nat * nat) :=
  match find (fun p => s_sources (solution_of_tables T) x (fst p)) K with
  | Some (_, keep) => kept_positions keep
  | None => []
  end.

(* The nodes given an argument or a parameter. *)
Definition witness_nodes (F1 : facts) : list node :=
  map (fun '(_, _, w) => w) (f_argument F1)
  ++ map (fun '(b, _, _) => b) (f_parameter F1).

(* Each witness node of [F1] with the moves of its node in the unit. *)
Definition reached_position_map (r : list (node * node)) (T : tables)
    (K : list (node * list bool)) (F1 : facts) : position_map :=
  map (fun x => (x, reached_positions T K (renamed r x))) (witness_nodes F1).

(* The map of the unit [e] and its first rebuilt unit. *)
Definition cc_position_map (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (preserve_direct_calls : bool) (r : list (node * node)) : position_map :=
  reached_position_map r T
    (changed_witnesses (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) e)
    (traverse_unit flag u
       (first_rebuild flag u e T cannot_change preserve_direct_calls)).

(* ======================================================================== *)
(* The premises                                                             *)
(* ======================================================================== *)

(* Every node given an argument reads its code id into a node with a use,
   as the call witnesses of the traversal do. *)
Definition argument_witnesses_called (F : facts) (T : tables) : bool :=
  forallb (fun '(_, _, w) => code_id_read_with_usage F T w) (f_argument F).

(* Every node given a parameter has a source, as the witnesses of code of
   the traversal do (their code id has any source). *)
Definition parameter_witnesses_sourced (F : facts) (T : tables) : bool :=
  forallb (fun '(b, _, _) => s_has_source (solution_of_tables T) b)
    (f_parameter F).

(* With the flag [Auto], every node given an argument reads its code id
   into a node with any usage (the call witnesses, by the invariant of
   the traversal on the nodes read for their code id of
   FlambdaReaperUnboxingRefinesWithin14WitnessProofs.v), so that
   [argument_witnesses_called] holds in tables closed under the rules. *)
Definition traverse_arguments_called_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables),
    check_closed is_local (traverse_unit Auto u e) T = true ->
    argument_witnesses_called (traverse_unit Auto u e) T = true.

(* With every flag, every node given a parameter gives, as a witness of
   code, the code id of the code, which has any source (the invariant of
   FlambdaReaperUnboxingRefinesWithin15ParamsProofs.v), so that
   [parameter_witnesses_sourced] holds in tables closed under the
   rules. *)
Definition traverse_parameters_sourced_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables),
    check_closed is_local (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true.

(* ======================================================================== *)
(* The map meets [moved_positions_ok]                                       *)
(* ======================================================================== *)

Definition reached_positions_ok_statement : Prop :=
  ∀ (is_local : field -> bool) (r : list (node * node))
    (K : list (node * list bool)) (F1 F : facts) (T : tables),
    least_solution (fun _ => false) F T ->
    argument_witnesses_called F T = true ->
    parameter_witnesses_sourced F T = true ->
    forallb (fun p => witness_may_change F T (fst p)) K = true ->
    analysis_within_read is_local r
      (move_positions (reached_position_map r T K F1) F1) F T
    = true ->
    analysis_within_pos is_local r (reached_position_map r T K F1) F1 F T
    = true.

Definition changed_witness_may_change_statement : Prop :=
  ∀ (F : facts) (T : tables) (cannot_change : list node) (k : node)
    (id : code_id),
    check_cc_closed F T cannot_change = true ->
    In (k, Field_code_id_of_call_witness, Node_code_id id) (f_constructor F) ->
    mem_node (Node_code_id id) cannot_change = false ->
    witness_may_change F T k = true.

Definition cc_positions_within_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    analysis_within_pos is_local r
      (cc_position_map flag u e T cannot_change preserve_direct_calls r)
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = true.

Definition cc_positions_plain_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
    (∀ id : code_id,
       among id (static_names code_ids_bound e) = true ->
       mem_node (Node_code_id id) cannot_change = true) ->
    analysis_within_pos is_local r
      (cc_position_map flag u e T cannot_change preserve_direct_calls r)
      (traverse_unit flag u
         (first_rebuild flag u e T cannot_change preserve_direct_calls))
      (traverse_unit flag u e) T
    = analysis_within_read is_local r
        (traverse_unit flag u
           (first_rebuild flag u e T cannot_change preserve_direct_calls))
        (traverse_unit flag u e) T.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The statements of FlambdaReaperUnboxingRefinesWithin14Spec.v with the
   map computed: [analysis_within_read] of the facts of the first rebuilt
   unit with their positions moved by [cc_position_map], in least tables
   of a unit that meets [argument_witnesses_called] and
   [parameter_witnesses_sourced], in place of [analysis_within_pos] with
   a map given. *)
Definition cc_positions_flow3_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition cc_positions_flow3_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition cc_positions_flow3_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition cc_positions_never_refines_cc_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition cc_positions_never_observably_local_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
    is_local_slots_only is_local ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_local_reads_used is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

Definition cc_positions_never_refines_observably_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (r : list (node * node)),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit flag u e) T = true ->
    check_field_used_exact is_local (traverse_unit flag u e) T = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    least_solution (fun _ => false) (traverse_unit flag u e) T ->
    argument_witnesses_called (traverse_unit flag u e) T = true ->
    parameter_witnesses_sourced (traverse_unit flag u e) T = true ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map flag u e T cannot_change preserve_direct_calls r)
         (traverse_unit flag u
            (first_rebuild flag u e T cannot_change preserve_direct_calls)))
      (traverse_unit flag u e) T
    = true ->
    calls_unboxing_unit_never_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).

(* [cc_positions_flow3_refines_observably_statement] with the flag
   [Auto]: least tables and the facts of the first rebuilt unit, moved by
   the map computed, within the unit's are all that is asked of the
   positions. *)
Definition cc_positions_auto_refines_observably_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (r : list (node * node)),
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_closed is_local (traverse_unit Auto u e) T = true ->
    check_field_used_exact is_local (traverse_unit Auto u e) T = true ->
    check_cc_closed (traverse_unit Auto u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true ->
    in_heap_fragment
      (first_rebuild Auto u e T cannot_change preserve_direct_calls)
    = true ->
    renaming_ok r e = true ->
    least_solution (fun _ => false) (traverse_unit Auto u e) T ->
    analysis_within_read is_local r
      (move_positions
         (cc_position_map Auto u e T cannot_change preserve_direct_calls r)
         (traverse_unit Auto u
            (first_rebuild Auto u e T cannot_change preserve_direct_calls)))
      (traverse_unit Auto u e) T
    = true ->
    calls_unboxing_unit_flow3_nr nr (traverse_unit Auto u e) T
      cannot_change (unit_code_deps Auto u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit Auto u e) T dominated to_unbox = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit Auto u e) T cannot_change
         (unit_code_deps Auto u e) dominated to_unbox preserve_direct_calls e).

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

(* The unit of [CcLeadingRefines] (FlambdaReaperUnboxingRefinesWithin14Spec.v,
   whose first rebuild deletes the first of the two parameters of code 50
   and the first argument of its call): its tables are least, it meets the
   two premises on witnesses, the map computed moves the positions as the
   map [CcLeadingRefines.pm] given there (the position 0 to 1 at the
   witness of known arity [m 7] of the code and at the call witness
   [m 11]), the facts of its first rebuilt unit with their positions so
   moved pass [analysis_within_read] with the renaming
   [CcLeadingRefines.r], and the unit refines its rebuilt unit up to
   observation by [cc_positions_flow3_refines_observably_statement]. *)
Definition cc_positions_example_statement : Prop :=
  least_solution (fun _ => false) CcLeadingRefines.facts
    CcLeadingRefines.tables
  ∧ argument_witnesses_called CcLeadingRefines.facts CcLeadingRefines.tables
    = true
  ∧ parameter_witnesses_sourced CcLeadingRefines.facts
      CcLeadingRefines.tables
    = true
  ∧ move_positions
      (cc_position_map Auto FlambdaReaperUnboxing.Examples.interface
         CcLeadingRefines.unit_expr CcLeadingRefines.tables
         CcLeadingRefines.cannot_change true CcLeadingRefines.r)
      CcLeadingRefines.facts1
    = move_positions CcLeadingRefines.pm CcLeadingRefines.facts1
  ∧ analysis_within_read (fun _ => false) CcLeadingRefines.r
      (move_positions
         (cc_position_map Auto FlambdaReaperUnboxing.Examples.interface
            CcLeadingRefines.unit_expr CcLeadingRefines.tables
            CcLeadingRefines.cannot_change true CcLeadingRefines.r)
         CcLeadingRefines.facts1)
      CcLeadingRefines.facts CcLeadingRefines.tables
    = true
  ∧ program_refines_observably CcLeadingRefines.unit_expr
      (rebuild_unit_unbox_fixed CcLeadingRefines.facts
         CcLeadingRefines.tables CcLeadingRefines.cannot_change
         CcLeadingRefines.code_deps [] [] true CcLeadingRefines.unit_expr).
