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

(* The proofs of FlambdaReaperUnboxingRefinesWithin20FrameSpec.v. Nothing
   here needs review.

   One lemma per operation of the traversal on the accumulator, each the
   same: an operation from [more_facts a x] is [more_facts] of the
   operation from [a] (and, for an operation that also gives a node or a
   list of nodes, it gives the same). The basic operations ([add_facts],
   [fresh], [add_code_dep], [push_apply_dep], [push_closure_dep],
   [note_simple]) hold by computation, with [app_assoc] for [add_facts];
   a fold of operations that do holds by induction on the list
   ([fold_frame]). Every other operation is proved by one tactic
   ([frame]): rewrite with the lemmas proved so far (the hint base
   [frame]), reduce, and case on each [match] whose scrutinee does not
   hold the accumulator with more facts (the arguments, the environment,
   the code deps, and the result of an operation from [a], which then
   stands on both sides); the operations defined by recursion on a list
   ([fresh_list], [closures_of_set], [unknown_arity_witness_deps],
   [unknown_arity_apply_deps]) by induction on it with the same tactic.
   The traversal is by FlambdaReaperFlowProofs.expr_handler_ind: a
   [Let_static] folds [prepare_binding], [traverse_static_binding] and
   [traverse_binding], the last of which traverses the body of the code
   (the hypothesis of the induction), the code deps read off the
   accumulator being the same.

   Moving the facts: an operation with the frame property, from [a], is
   its result from [a] with no facts, with the facts of [a] at the back
   ([op_adds]); moving the facts maps each part, and leaves those added
   as they are ([frame_moved]). [facts_moved_positions] is
   FlambdaReaperUnboxingRefinesWithin16SimProofs.move_positions_of_list
   ([moved_fact] is its [move_fact]). *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaWellFormedSpec FlambdaReaperGraphSpec
  FlambdaReaperTraversal FlambdaReaperUnboxingRefinesWithin14Spec
  FlambdaReaperUnboxingRefinesWithin20FrameSpec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperUnboxingRefinesWithin16SimProofs.
Import ListNotations.

Lemma add_facts_frame (fcts : list fact) (a : acc) (x : list fact) :
  add_facts fcts (more_facts a x) = more_facts (add_facts fcts a) x.
Proof. unfold add_facts, more_facts. cbn. rewrite app_assoc. reflexivity. Qed.

Lemma add_fact_frame (fct : fact) (a : acc) (x : list fact) :
  add_fact fct (more_facts a x) = more_facts (add_fact fct a) x.
Proof. exact (add_facts_frame [fct] a x). Qed.

Lemma fresh_frame (a : acc) (x : list fact) :
  fresh (more_facts a x) = (fst (fresh a), more_facts (snd (fresh a)) x).
Proof. reflexivity. Qed.

Lemma add_code_dep_frame id cd (a : acc) (x : list fact) :
  add_code_dep id cd (more_facts a x) = more_facts (add_code_dep id cd a) x.
Proof. reflexivity. Qed.

Lemma push_apply_dep_frame d (a : acc) (x : list fact) :
  push_apply_dep d (more_facts a x) = more_facts (push_apply_dep d a) x.
Proof. reflexivity. Qed.

Lemma push_closure_dep_frame d (a : acc) (x : list fact) :
  push_closure_dep d (more_facts a x) = more_facts (push_closure_dep d a) x.
Proof. reflexivity. Qed.

Lemma note_simple_frame s (a : acc) (x : list fact) :
  note_simple s (more_facts a x) = more_facts (note_simple s a) x.
Proof. destruct s; reflexivity. Qed.

Lemma acc_code_deps_more (a : acc) (x : list fact) :
  acc_code_deps (more_facts a x) = acc_code_deps a.
Proof. reflexivity. Qed.

(* A fold of operations each of which keeps the facts at the back. *)
Lemma fold_frame {B : Type} (f : acc -> B -> acc) (l : list B) (a : acc)
    (x : list fact) :
  (∀ (b : B) (a : acc),
     In b l -> f (more_facts a x) b = more_facts (f a b) x) ->
  fold_left f l (more_facts a x) = more_facts (fold_left f l a) x.
Proof.
  revert a. induction l as [ | b l IH]; intros a H; [ reflexivity | ].
  cbn [fold_left]. rewrite (H b a (or_introl eq_refl)).
  apply IH. intros b' a' Hb'. exact (H b' a' (or_intror Hb')).
Qed.

Lemma note_simples_frame l (a : acc) (x : list fact) :
  note_simples l (more_facts a x) = more_facts (note_simples l a) x.
Proof.
  unfold note_simples. apply fold_frame. intros s a' _.
  apply note_simple_frame.
Qed.

Create Rewrite HintDb frame.

#[local] Hint Rewrite add_facts_frame add_fact_frame fresh_frame
  add_code_dep_frame push_apply_dep_frame push_closure_dep_frame
  note_simple_frame note_simples_frame acc_code_deps_more : frame.

(* The term [t] holds an accumulator with more facts. *)
Ltac has_more t := match t with context [more_facts _ _] => idtac end.

(* A case on a [match] whose scrutinee holds no accumulator with more
   facts and is not a projection of a pair (the result of an operation
   from [a], on which the other side has the [match]). *)
Ltac frame_destruct :=
  match goal with
  | |- context [match ?t with _ => _ end] =>
      lazymatch t with
      | pair _ _ => fail
      | fst _ => fail
      | snd _ => fail
      | _ => tryif has_more t then fail
             else (let E := fresh "E" in destruct t eqn:E)
      end
  end.

(* Rewrite with the lemmas so far, reduce, and case on the matches. *)
Ltac frame :=
  repeat (progress (autorewrite with frame; cbn [fst snd])
          || frame_destruct);
  try reflexivity.

(* [frame], rewriting with [H] (the hypothesis of an induction) too. *)
Ltac frame_using H :=
  repeat (progress (autorewrite with frame; try rewrite H; cbn [fst snd])
          || frame_destruct);
  try reflexivity.

Lemma fresh_list_frame n (a : acc) (x : list fact) :
  fresh_list n (more_facts a x)
  = (fst (fresh_list n a), more_facts (snd (fresh_list n a)) x).
Proof.
  revert a. induction n as [ | n IH]; intros a; [ reflexivity | ].
  cbn [fresh_list]. rewrite fresh_frame. cbn [fst snd].
  destruct (fresh a) as [v a1]. cbn [fst snd]. rewrite IH.
  destruct (fresh_list n a1) as [vs a2]. reflexivity.
Qed.
#[local] Hint Rewrite fresh_list_frame : frame.

Lemma find_cont_frame env k count (a : acc) (x : list fact) :
  find_cont env k count (more_facts a x)
  = (fst (find_cont env k count a),
     more_facts (snd (find_cont env k count a)) x).
Proof. unfold find_cont. frame. Qed.

Lemma cond_any_usage_frame env s (a : acc) (x : list fact) :
  cond_any_usage env s (more_facts a x) = more_facts (cond_any_usage env s a) x.
Proof. unfold cond_any_usage. frame. Qed.

Lemma cond_alias_frame env from to_ (a : acc) (x : list fact) :
  cond_alias env from to_ (more_facts a x)
  = more_facts (cond_alias env from to_ a) x.
Proof. unfold cond_alias. frame. Qed.
#[local] Hint Rewrite find_cont_frame cond_any_usage_frame cond_alias_frame
  : frame.

Lemma create_known_arity_call_witness_frame id params returns exn
    (a : acc) (x : list fact) :
  create_known_arity_call_witness id params returns exn (more_facts a x)
  = (fst (create_known_arity_call_witness id params returns exn a),
     more_facts
       (snd (create_known_arity_call_witness id params returns exn a)) x).
Proof. unfold create_known_arity_call_witness. frame. Qed.

Lemma create_unknown_arity_tupled_call_witnesses_frame id params returns exn
    (a : acc) (x : list fact) :
  create_unknown_arity_tupled_call_witnesses id params returns exn
    (more_facts a x)
  = (fst (create_unknown_arity_tupled_call_witnesses id params returns exn
            a),
     more_facts
       (snd (create_unknown_arity_tupled_call_witnesses id params returns
               exn a))
       x).
Proof. unfold create_unknown_arity_tupled_call_witnesses. frame. Qed.

Lemma unknown_arity_witness_deps_frame id returns exn l (a : acc)
    (x : list fact) :
  unknown_arity_witness_deps id returns exn l (more_facts a x)
  = more_facts (unknown_arity_witness_deps id returns exn l a) x.
Proof.
  revert a. induction l as [ | [first witness] l IH]; intros a;
    [ reflexivity | ].
  cbn [unknown_arity_witness_deps].
  destruct l as [ | [p w] l]; frame_using IH.
Qed.
#[local] Hint Rewrite create_known_arity_call_witness_frame
  create_unknown_arity_tupled_call_witnesses_frame
  unknown_arity_witness_deps_frame : frame.

Lemma create_unknown_arity_call_witnesses_frame id is_tupled params_arity
    params returns exn (a : acc) (x : list fact) :
  create_unknown_arity_call_witnesses id is_tupled params_arity params
    returns exn (more_facts a x)
  = (fst (create_unknown_arity_call_witnesses id is_tupled params_arity
            params returns exn a),
     more_facts
       (snd (create_unknown_arity_call_witnesses id is_tupled params_arity
               params returns exn a))
       x).
Proof.
  unfold create_unknown_arity_call_witnesses,
    create_unknown_arity_non_tupled_call_witnesses.
  destruct is_tupled; frame.
Qed.
#[local] Hint Rewrite create_unknown_arity_call_witnesses_frame : frame.

Lemma prepare_code_frame id c (a : acc) (x : list fact) :
  prepare_code id c (more_facts a x) = more_facts (prepare_code id c a) x.
Proof. unfold prepare_code. frame. Qed.

Lemma prepare_binding_frame b (a : acc) (x : list fact) :
  prepare_binding b (more_facts a x) = more_facts (prepare_binding b a) x.
Proof. destruct b; cbn [prepare_binding]; [ apply prepare_code_frame | | ];
  reflexivity. Qed.
#[local] Hint Rewrite prepare_code_frame prepare_binding_frame : frame.

Lemma record_set_of_closures_deps_frame env closures function_slots
    value_slots (a : acc) (x : list fact) :
  record_set_of_closures_deps env closures function_slots value_slots
    (more_facts a x)
  = more_facts (record_set_of_closures_deps env closures function_slots
            value_slots a) x.
Proof.
  unfold record_set_of_closures_deps. apply fold_frame.
  intros [base code] a' _. frame.
Qed.

Lemma closures_of_set_frame y slot others decls (a : acc) (x : list fact) :
  closures_of_set y slot others decls (more_facts a x)
  = (fst (closures_of_set y slot others decls a),
     more_facts (snd (closures_of_set y slot others decls a)) x).
Proof.
  revert a. induction decls as [ | [f id] decls IH]; intros a;
    [ reflexivity | ].
  cbn [closures_of_set]. frame_using IH.
Qed.
#[local] Hint Rewrite record_set_of_closures_deps_frame closures_of_set_frame
  : frame.

Lemma traverse_closure_of_set_frame env y slot decls value_slots (a : acc)
    (x : list fact) :
  traverse_closure_of_set env y slot decls value_slots (more_facts a x)
  = more_facts (traverse_closure_of_set env y slot decls value_slots a) x.
Proof. unfold traverse_closure_of_set. frame. Qed.

Lemma block_deps_frame base fields (a : acc) (x : list fact) :
  block_deps base fields (more_facts a x)
  = more_facts (block_deps base fields a) x.
Proof. unfold block_deps. frame. Qed.
#[local] Hint Rewrite traverse_closure_of_set_frame block_deps_frame : frame.

Lemma traverse_prim_frame env y p args (a : acc) (x : list fact) :
  traverse_prim env y p args (more_facts a x)
  = more_facts (traverse_prim env y p args a) x.
Proof. unfold traverse_prim. frame. Qed.
#[local] Hint Rewrite traverse_prim_frame : frame.

Lemma traverse_named_frame env y d (a : acc) (x : list fact) :
  traverse_named env y d (more_facts a x)
  = more_facts (traverse_named env y d a) x.
Proof. unfold traverse_named. frame. Qed.

Lemma traverse_static_binding_frame env b (a : acc) (x : list fact) :
  traverse_static_binding env b (more_facts a x)
  = more_facts (traverse_static_binding env b a) x.
Proof. unfold traverse_static_binding. frame. Qed.
#[local] Hint Rewrite traverse_named_frame traverse_static_binding_frame
  : frame.

Lemma make_known_arity_apply_widget_frame env ap returns exn (a : acc)
    (x : list fact) :
  make_known_arity_apply_widget env ap returns exn (more_facts a x)
  = (fst (make_known_arity_apply_widget env ap returns exn a),
     more_facts (snd (make_known_arity_apply_widget env ap returns exn a)) x).
Proof. unfold make_known_arity_apply_widget. frame. Qed.

Lemma unknown_arity_apply_deps_frame returns exn called l (a : acc)
    (x : list fact) :
  unknown_arity_apply_deps returns exn called l (more_facts a x)
  = more_facts (unknown_arity_apply_deps returns exn called l a) x.
Proof.
  revert a. induction l as [ | [first witness] l IH]; intros a;
    [ reflexivity | ].
  cbn [unknown_arity_apply_deps].
  destruct l as [ | [p w] l]; frame_using IH.
Qed.
#[local] Hint Rewrite make_known_arity_apply_widget_frame
  unknown_arity_apply_deps_frame : frame.

Lemma make_unknown_arity_apply_widget_frame env ap returns exn (a : acc)
    (x : list fact) :
  make_unknown_arity_apply_widget env ap returns exn (more_facts a x)
  = (fst (make_unknown_arity_apply_widget env ap returns exn a),
     more_facts (snd (make_unknown_arity_apply_widget env ap returns exn a)) x).
Proof. unfold make_unknown_arity_apply_widget. frame. Qed.

Lemma add_apply_frame env id callee widget b (a : acc) (x : list fact) :
  add_apply env id callee widget b (more_facts a x)
  = more_facts (add_apply env id callee widget b a) x.
Proof. unfold add_apply. frame. Qed.
#[local] Hint Rewrite make_unknown_arity_apply_widget_frame add_apply_frame
  : frame.

Lemma traverse_call_kind_frame env ap exn_arg return_args (a : acc)
    (x : list fact) :
  traverse_call_kind env ap exn_arg return_args (more_facts a x)
  = more_facts (traverse_call_kind env ap exn_arg return_args a) x.
Proof. unfold traverse_call_kind. frame. Qed.
#[local] Hint Rewrite traverse_call_kind_frame : frame.

Lemma traverse_apply_frame env ap (a : acc) (x : list fact) :
  traverse_apply env ap (more_facts a x)
  = more_facts (traverse_apply env ap a) x.
Proof. unfold traverse_apply. frame. Qed.

Lemma apply_cont_deps_frame env ac (a : acc) (x : list fact) :
  apply_cont_deps env ac (more_facts a x)
  = more_facts (apply_cont_deps env ac a) x.
Proof. unfold apply_cont_deps. frame. Qed.
#[local] Hint Rewrite traverse_apply_frame apply_cont_deps_frame : frame.

Lemma traverse_switch_frame env scrutinee arms (a : acc) (x : list fact) :
  traverse_switch env scrutinee arms (more_facts a x)
  = more_facts (traverse_switch env scrutinee arms a) x.
Proof.
  unfold traverse_switch. rewrite cond_any_usage_frame.
  apply fold_frame. intros [z ac] a' _. apply apply_cont_deps_frame.
Qed.

Lemma exn_handler_deps_frame env h (a : acc) (x : list fact) :
  exn_handler_deps env h (more_facts a x)
  = more_facts (exn_handler_deps env h a) x.
Proof. unfold exn_handler_deps. frame. Qed.
#[local] Hint Rewrite traverse_switch_frame exn_handler_deps_frame : frame.

(* The traversal from an accumulator with more facts at the back adds the
   same facts. *)
Lemma traverse_frame_all :
  (∀ e env (a : acc) (x : list fact),
     traverse env e (more_facts a x) = more_facts (traverse env e a) x)
  ∧ (∀ h env (a : acc) (x : list fact),
       traverse_handler env h (more_facts a x)
       = more_facts (traverse_handler env h a) x).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - intros y kind d body IH env a x. cbn [traverse].
    rewrite traverse_named_frame. apply IH.
  - intros bindings body IHc IH env a x. cbn [traverse].
    rewrite (fold_frame (fun a b => prepare_binding b a) bindings a x
               (fun b a' _ => prepare_binding_frame b a' x)).
    rewrite (fold_frame (fun a b => traverse_static_binding env b a)
               bindings _ x
               (fun b a' _ => traverse_static_binding_frame env b a' x)).
    rewrite (fold_frame (fun a b => traverse_binding env b a) bindings _ x);
      [ apply IH | ].
    intros [id c | id | s const] a' Hin; cbn [traverse_binding];
      [ | reflexivity | reflexivity ].
    destruct c as [params mc ret exn md cbody].
    cbn [traverse_code]. rewrite acc_code_deps_more.
    destruct (lookup id (acc_code_deps a')) as [cd | ]; [ | reflexivity ].
    rewrite add_facts_frame. apply (IHc id _ Hin).
  - intros k h body IHh IH env a x. cbn [traverse].
    rewrite IHh, exn_handler_deps_frame. apply IH.
  - intros handlers body IHh IH env a x. cbn [traverse].
    rewrite (fold_frame
               (fun a '(_, h) =>
                  traverse_handler (add_rec_conts env handlers) h a)
               handlers a x);
      [ apply IH | ].
    intros [k h] a' Hin. exact (IHh k h Hin _ a' x).
  - intros ap env a x. cbn [traverse]. apply traverse_apply_frame.
  - intros ac env a x. cbn [traverse]. apply apply_cont_deps_frame.
  - intros scrutinee arms env a x. cbn [traverse].
    apply traverse_switch_frame.
  - reflexivity.
  - intros params md handler IH env a x. cbn [traverse_handler]. apply IH.
Qed.

Theorem traverse_frame : traverse_frame_statement.
Proof. intros env e a x. exact (proj1 traverse_frame_all e env a x). Qed.

Theorem traverse_handler_frame : traverse_handler_frame_statement.
Proof. intros env h a x. exact (proj2 traverse_frame_all h env a x). Qed.

Theorem traverse_code_frame : traverse_code_frame_statement.
Proof.
  intros env id c a x.
  destruct c as [params mc ret exn md body]. cbn [traverse_code].
  rewrite acc_code_deps_more.
  destruct (lookup id (acc_code_deps a)) as [cd | ]; [ | reflexivity ].
  rewrite add_facts_frame. apply traverse_frame.
Qed.

Lemma more_facts_cleared (a : acc) :
  more_facts (facts_cleared a) (acc_facts a) = a.
Proof. destruct a. reflexivity. Qed.

Theorem traverse_adds : traverse_adds_statement.
Proof.
  intros env e a.
  rewrite <- (traverse_frame env e (facts_cleared a) (acc_facts a)).
  rewrite more_facts_cleared. reflexivity.
Qed.

(* ======================================================================== *)
(* Moving the facts of the accumulator                                      *)
(* ======================================================================== *)

Lemma op_adds (op : acc -> acc) (a : acc) :
  (∀ (a' : acc) (x : list fact),
     op (more_facts a' x) = more_facts (op a') x) ->
  op a = more_facts (op (facts_cleared a)) (acc_facts a).
Proof.
  intros Hop. rewrite <- Hop, more_facts_cleared. reflexivity.
Qed.

Lemma facts_cleared_moved (pm : position_map) (a : acc) :
  facts_cleared (facts_moved pm a) = facts_cleared a.
Proof. reflexivity. Qed.

Lemma facts_moved_more (pm : position_map) (a : acc) (x : list fact) :
  facts_moved pm (more_facts a x)
  = more_facts (facts_moved pm a) (map (moved_fact pm) x).
Proof.
  unfold facts_moved, more_facts. cbn. rewrite map_app. reflexivity.
Qed.

Lemma facts_moved_id (pm : position_map) (a : acc) :
  (∀ g : fact, In g (acc_facts a) -> moved_fact pm g = g) ->
  facts_moved pm a = a.
Proof.
  intros H. destruct a as [n fs cds ads cls syms].
  unfold facts_moved. cbn [acc_next acc_facts acc_code_deps acc_apply_deps
    acc_closure_deps acc_symbols] in *.
  rewrite (map_ext_in (moved_fact pm) (fun g => g) fs H), map_id.
  reflexivity.
Qed.

Theorem frame_moved : frame_moved_statement.
Proof.
  intros op pm a Hop Hnew.
  rewrite (op_adds op (facts_moved pm a) Hop), facts_cleared_moved.
  rewrite (op_adds op a Hop).
  rewrite facts_moved_more, (facts_moved_id pm _ Hnew).
  reflexivity.
Qed.

Theorem traverse_moved : traverse_moved_statement.
Proof.
  intros pm env e a Hnew.
  exact (frame_moved (traverse env e) pm a (traverse_frame env e) Hnew).
Qed.

Theorem facts_moved_positions : facts_moved_positions_statement.
Proof.
  intros pm a. symmetry.
  exact (FlambdaReaperUnboxingRefinesWithin16SimProofs.move_positions_of_list
           pm (acc_facts a)).
Qed.
