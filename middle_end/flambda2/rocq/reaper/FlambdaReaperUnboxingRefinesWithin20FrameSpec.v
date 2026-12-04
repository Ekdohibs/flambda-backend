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

(* The traversal reads nothing of the facts of its accumulator: from an
   accumulator with more facts at the back, it adds the same facts and
   ends with the same facts at the back. The first step of the relation
   of the two runs for code whose parameters are deleted before a kept
   one (FlambdaReaperUnboxingRefinesWithin18Spec.v, "Left"): the facts of
   the first run can be moved at the back of the accumulator, and the
   rest of the traversal is the same.

   This file is to be reviewed: [more_facts], [facts_cleared] and the
   statements. The proofs are in
   FlambdaReaperUnboxingRefinesWithin20FrameProofs.v, which needs no
   review.

   [acc_facts] is only copied or prepended to: [add_facts] puts the new
   facts in front, every other operation of the accumulator keeps the
   facts as they are, and no operation reads them (they read the counter
   of made nodes, the code deps and the arguments).

   - [traverse_frame_statement]: [traverse] from [more_facts a x] is
     [more_facts] of [traverse] from [a], with the same [x]; and so for
     [traverse_handler] ([traverse_handler_frame_statement]) and for the
     code that a [Let_static] binds ([traverse_code_frame_statement]).
   - [traverse_adds_statement]: the traversal from [a] is the traversal
     from [a] with no facts, with the facts of [a] at the back: what it
     adds and the rest of its accumulator do not depend on the facts it
     starts from.

   The relation of the two runs asks each fact of the first run, renamed,
   to be one of the unit; where a parameter is deleted before a kept one,
   the argument and parameter facts of the witnesses of the code are to
   be moved first ([moved_fact], the move of
   FlambdaReaperUnboxingRefinesWithin14Spec.move_positions, fact by fact).
   By the frame, moving the facts of the accumulator commutes with every
   step that adds no fact that the map moves, so those steps of the
   relation hold of the accumulator with its facts moved as they hold of
   the accumulator.
   - [frame_moved_statement]: an operation [op] on the accumulator with
     the frame property (from [more_facts a x], [more_facts] of [op a])
     whose facts added from [a] with no facts the map [pm] leaves as they
     are, from [a] with its facts moved, is [op a] with its facts moved.
   - [traverse_moved_statement]: so for the traversal of a term.
   - [facts_moved_positions_statement]: the facts of the accumulator with
     its facts moved are those of the accumulator moved by
     [move_positions]. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperUnboxingRefinesWithin14Spec.
Import ListNotations.

(* The accumulator [a] with the facts [x] after its own. *)
Definition more_facts (a : acc) (x : list fact) : acc :=
  {| acc_next := acc_next a; acc_facts := acc_facts a ++ x;
     acc_code_deps := acc_code_deps a; acc_apply_deps := acc_apply_deps a;
     acc_closure_deps := acc_closure_deps a; acc_symbols := acc_symbols a |}.

(* The accumulator [a] with no facts. *)
Definition facts_cleared (a : acc) : acc :=
  {| acc_next := acc_next a; acc_facts := [];
     acc_code_deps := acc_code_deps a; acc_apply_deps := acc_apply_deps a;
     acc_closure_deps := acc_closure_deps a; acc_symbols := acc_symbols a |}.

Definition traverse_frame_statement : Prop :=
  ∀ (env : traverse_env) (e : expr) (a : acc) (x : list fact),
    traverse env e (more_facts a x) = more_facts (traverse env e a) x.

Definition traverse_handler_frame_statement : Prop :=
  ∀ (env : traverse_env) (h : continuation_handler) (a : acc)
    (x : list fact),
    traverse_handler env h (more_facts a x)
    = more_facts (traverse_handler env h a) x.

Definition traverse_code_frame_statement : Prop :=
  ∀ (env : traverse_env) (id : code_id) (c : code) (a : acc)
    (x : list fact),
    traverse_code env id c (more_facts a x)
    = more_facts (traverse_code env id c a) x.

Definition traverse_adds_statement : Prop :=
  ∀ (env : traverse_env) (e : expr) (a : acc),
    traverse env e a = more_facts (traverse env e (facts_cleared a))
                         (acc_facts a).

(* ======================================================================== *)
(* Moving the facts of the accumulator                                      *)
(* ======================================================================== *)

(* The fact [g] with its position moved by [pm], as [move_positions] moves
   the argument and parameter facts. *)
Definition moved_fact (pm : position_map) (g : fact) : fact :=
  match g with
  | Fact_argument a i w => Fact_argument a (moved pm w i) w
  | Fact_parameter b i t => Fact_parameter b (moved pm b i) t
  | _ => g
  end.

(* The accumulator [a] with its facts moved by [pm]. *)
Definition facts_moved (pm : position_map) (a : acc) : acc :=
  {| acc_next := acc_next a; acc_facts := map (moved_fact pm) (acc_facts a);
     acc_code_deps := acc_code_deps a; acc_apply_deps := acc_apply_deps a;
     acc_closure_deps := acc_closure_deps a; acc_symbols := acc_symbols a |}.

Definition frame_moved_statement : Prop :=
  ∀ (op : acc -> acc) (pm : position_map) (a : acc),
    (∀ (a' : acc) (x : list fact),
       op (more_facts a' x) = more_facts (op a') x) ->
    (∀ g : fact,
       In g (acc_facts (op (facts_cleared a))) -> moved_fact pm g = g) ->
    op (facts_moved pm a) = facts_moved pm (op a).

Definition traverse_moved_statement : Prop :=
  ∀ (pm : position_map) (env : traverse_env) (e : expr) (a : acc),
    (∀ g : fact,
       In g (acc_facts (traverse env e (facts_cleared a))) ->
       moved_fact pm g = g) ->
    traverse env e (facts_moved pm a) = facts_moved pm (traverse env e a).

Definition facts_moved_positions_statement : Prop :=
  ∀ (pm : position_map) (a : acc),
    facts_of_list (acc_facts (facts_moved pm a))
    = move_positions pm (facts_of_list (acc_facts a)).
