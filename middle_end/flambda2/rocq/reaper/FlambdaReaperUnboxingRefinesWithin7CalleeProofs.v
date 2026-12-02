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

(* The aliases on any source of the traversal of the first rebuilt unit of
   a unit of the plain class of FlambdaReaperUnboxingRefinesWithin4Spec.v.
   Nothing here needs review.

   [add_apply] gives such aliases only at a direct call with [Auto], on the
   callee of the call, a simple (not a node that the traversal makes); the
   same step reads the field of known arity off the callee into the apply
   node, which [make_known_arity_apply_widget] aliases to the witness of
   the call at top level, or under the code id of the code that holds the
   call by a propagate, and reads the code id of the witness into a node
   with any usage. The first rebuild binds code only where its code id has
   a use, and the traversal sets the current code id only in the bodies of
   the code that the unit binds ([rebuilt_callee_facts]). The proof is
   that of FlambdaReaperUnboxingRefinesWithin6PoisonProofs.v with these
   facts as what [good] asks of an alias on any source, and nothing of the
   other facts. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs FlambdaBindersSpec
  FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperRebuild
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin5SimProofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs.
Import ListNotations.

Abbreviation known := (Field_call_witness Known_arity_code_pointer).

Definition not_made (x : node) : Prop := ∀ k, x <> Node_made k.

Lemma simple_not_made (s : simple) : not_made (node_of_simple s).
Proof. intros k. destruct s; discriminate. Qed.

Section Shape.

(* The facts at the end of the traversal, and the code ids whose code the
   traversal may be in. *)
Variable Lfin : list fact.
Variable ok : code_id -> Prop.

(* The facts that a direct call with [Auto] gives its callee [c]. *)
Definition callee_facts (c : node) : Prop :=
  ∃ aw w called,
    Fact_accessor aw known c ∈ Lfin
    ∧ Fact_accessor called Field_code_id_of_call_witness w ∈ Lfin
    ∧ Fact_any_usage called ∈ Lfin
    ∧ (Fact_alias w aw ∈ Lfin
       ∨ ∃ id, ok id ∧ Fact_propagate (Node_code_id id) w aw ∈ Lfin).

Definition good (g : fact) : Prop :=
  match g with
  | Fact_alias_if_any_source c _ _ => not_made c ∧ callee_facts c
  | _ => True
  end.

Definition all_good (a : acc) : Prop := ∀ g, g ∈ acc_facts a -> good g.

Definition env_ok (env : traverse_env) : Prop :=
  ∀ id, env_current_code_id env = Some id -> ok id.

(* Each fact of a list given by a term, but an alias on any source, is
   good. *)
Ltac nog_tac :=
  let g := fresh "g" in let H := fresh "H" in
  intros g H;
  repeat match type of H with
  | In _ (_ ++ _) => apply in_app_or in H; destruct H as [H | H]
  | In _ (map _ _) =>
    let y := fresh "y" in
    apply in_map_iff in H; destruct H as [y [H _]]
  | In _ (flat_map _ _) =>
    let y := fresh "y" in
    apply in_flat_map in H; destruct H as [y [_ H]]
  | In _ (_ :: _) => destruct H as [H | H]
  | In _ [] => destruct H
  | In _ (match ?t with _ => _ end) => destruct t
  end;
  repeat match goal with y : prod _ _ |- _ => destruct y end;
  subst; cbn [good]; try exact I.

Lemma ag_add (L : list fact) (a : acc) :
  all_good a -> (∀ g, g ∈ L -> good g) -> all_good (add_facts L a).
Proof.
  intros H HL g Hg. cbn in Hg.
  apply in_app_or in Hg as [Hg | Hg]; [ exact (HL g Hg) | exact (H g Hg) ].
Qed.

Lemma ag_keeps (a a' : acc) :
  all_good a -> acc_facts a' = acc_facts a -> all_good a'.
Proof. intros H E g Hg. rewrite E in Hg. exact (H g Hg). Qed.

Lemma ag_fresh (a : acc) : all_good a -> all_good (snd (fresh a)).
Proof. intros H. exact (ag_keeps a _ H eq_refl). Qed.

Lemma ag_fresh_list (n : nat) (a : acc) :
  all_good a -> all_good (snd (fresh_list n a)).
Proof.
  revert a. induction n as [ | n IH]; intros a H; [ exact H | ].
  cbn [fresh_list]. destruct (fresh a) as [x a0] eqn:E.
  destruct (fresh_list n a0) as [xs a1] eqn:E1. cbn [snd].
  specialize (IH a0). rewrite E1 in IH. apply IH.
  pose proof (ag_fresh a H) as G0. rewrite E in G0. exact G0.
Qed.

Lemma ag_note (s : simple) (a : acc) : all_good a -> all_good (note_simple s a).
Proof. intros H. destruct s; exact (ag_keeps a _ H eq_refl). Qed.

Lemma ag_notes (l : list simple) (a : acc) :
  all_good a -> all_good (note_simples l a).
Proof.
  unfold note_simples. revert a. induction l as [ | s l IH]; intros a H;
    [ exact H | ].
  cbn [List.fold_left]. apply IH. apply ag_note. exact H.
Qed.

Lemma ag_push_apply (d : apply_dep) (a : acc) :
  all_good a -> all_good (push_apply_dep d a).
Proof. intros H. exact (ag_keeps a _ H eq_refl). Qed.

Lemma ag_push_closure (d : closure_dep) (a : acc) :
  all_good a -> all_good (push_closure_dep d a).
Proof. intros H. exact (ag_keeps a _ H eq_refl). Qed.

Lemma ag_add_code_dep (id : code_id) (cd : code_dep) (a : acc) :
  all_good a -> all_good (add_code_dep id cd a).
Proof. intros H. exact (ag_keeps a _ H eq_refl). Qed.

(* [add_apply]: the aliases on any source of [Auto] are on the callee. *)
Lemma ag_add_apply (env : traverse_env) (id : code_id) (cl cw : node)
    (b : bool) (a : acc) :
  all_good a -> (b = true -> not_made cl ∧ callee_facts cl) ->
  all_good (add_apply env id cl cw b a).
Proof.
  intros H Hc. unfold add_apply. destruct b; [ | apply ag_push_apply; exact H ].
  destruct (Hc eq_refl) as [Hm Hcf].
  pose proof (ag_fresh a H) as G1.
  destruct (fresh a) as [n1 a1] eqn:E1. cbn [snd] in G1.
  pose proof (ag_fresh a1 G1) as G2.
  destruct (fresh a1) as [n2 a2] eqn:E2. cbn [snd] in G2.
  apply ag_push_apply. apply ag_add; [ exact G2 | ].
  intros g [<- | [<- | []]]; exact (conj Hm Hcf).
Qed.

Lemma ag_find_cont (env : traverse_env) (c : continuation) (n : nat)
    (a : acc) :
  all_good a -> all_good (snd (find_cont env c n a)).
Proof.
  intros H. unfold find_cont. destruct (lookup c _); [ exact H | ].
  destruct (fresh_list n a) as [ps b] eqn:E. cbn [snd].
  apply ag_add; [ | nog_tac ].
  pose proof (ag_fresh_list n a H) as G0. rewrite E in G0. exact G0.
Qed.

Lemma ag_cond_any_usage (env : traverse_env) (s : simple) (a : acc) :
  all_good a -> all_good (cond_any_usage env s a).
Proof.
  intros H. unfold cond_any_usage.
  destruct (env_current_code_id env); apply ag_add;
    try (apply ag_note; exact H); nog_tac.
Qed.

Lemma ag_cond_alias (env : traverse_env) (x y : node) (a : acc) :
  all_good a -> all_good (cond_alias env x y a).
Proof.
  intros H. unfold cond_alias.
  destruct (env_current_code_id env); apply ag_add; try exact H; nog_tac.
Qed.

Lemma ag_block_deps (base : node) (fields : list simple) (a : acc) :
  all_good a -> all_good (block_deps base fields a).
Proof.
  intros H. unfold block_deps. apply ag_add; [ apply ag_notes; exact H | ].
  nog_tac.
Qed.

Lemma ag_accessor_fact (x : node) (f : field) (s : simple) (a : acc) :
  all_good a ->
  all_good (add_fact (Fact_accessor x f (node_of_simple s)) (note_simple s a)).
Proof.
  intros H. apply ag_add; [ apply ag_note; exact H | ]. nog_tac.
Qed.

Lemma ag_default (env : traverse_env) (x : variable) (p : prim)
    (ns : list node) (a : acc) :
  all_good a ->
  all_good
    (add_facts
       (Fact_any_source (Node_variable x)
        :: map (fun from => Fact_use (Node_variable x) from) ns)
       (if prim_has_arbitrary_effects p then cond_any_usage env (Var x) a
        else a)).
Proof.
  intros H. apply ag_add; [ | nog_tac ].
  destruct (prim_has_arbitrary_effects p);
    [ apply ag_cond_any_usage; exact H | exact H ].
Qed.

Lemma ag_traverse_prim (env : traverse_env) (x : variable) (p : prim)
    (args : list simple) (a : acc) :
  all_good a -> all_good (traverse_prim env x p args a).
Proof.
  intros H. unfold traverse_prim.
  destruct p as [u | b | v | h | rp];
    [ destruct u | | destruct v | destruct h | destruct rp ];
    try destruct variant_only; try destruct mut;
    try (apply ag_block_deps; exact H);
    destruct args as [ | s0 [ | s1 rest ] ];
    try (apply ag_default; exact H);
    try (apply ag_add; [ apply ag_accessor_fact; exact H | ]; nog_tac);
    try (apply ag_accessor_fact; exact H);
    try exact H.
  all: apply ag_add; [ apply ag_note; exact H | ]; nog_tac.
Qed.

Lemma ag_record_set (env : traverse_env)
    (closures : list (node * option code_id))
    (function_slots : list (function_slot * node))
    (value_slots : list (value_slot * simple)) :
  ∀ a, all_good a ->
  all_good (record_set_of_closures_deps env closures function_slots
              value_slots a).
Proof.
  unfold record_set_of_closures_deps.
  induction closures as [ | [base code] closures IH]; intros a H;
    [ exact H | ].
  cbn [List.fold_left]. apply IH. apply ag_add.
  - apply ag_notes. destruct code;
      [ apply ag_push_closure; exact H | exact H ].
  - nog_tac.
Qed.

Lemma ag_closures_of_set (x : variable) (slot : function_slot)
    (others : list (function_slot * variable)) :
  ∀ (decls : list (function_slot * code_id)) (a : acc),
    all_good a -> all_good (snd (closures_of_set x slot others decls a)).
Proof.
  induction decls as [ | [f id] decls IH]; intros a H; [ exact H | ].
  cbn [closures_of_set].
  destruct (if Pos.eqb f slot then (Node_variable x, a)
            else match lookup f others with
                 | Some y => (Node_variable y, a)
                 | None => fresh a
                 end) as [name b] eqn:E.
  assert (Hb : all_good b).
  { destruct (Pos.eqb f slot); [ injection E as _ <-; exact H | ].
    destruct (lookup f others); [ injection E as _ <-; exact H | ].
    pose proof (ag_fresh a H) as G0. rewrite E in G0. exact G0. }
  destruct (closures_of_set x slot others decls b) as [rest c] eqn:E2.
  pose proof (IH b Hb) as H1. rewrite E2 in H1. exact H1.
Qed.

Lemma ag_closure_of_set (env : traverse_env) (x : variable)
    (slot : function_slot) (decls : list (function_slot * code_id))
    (vs : list (value_slot * simple)) (a : acc) :
  all_good a -> all_good (traverse_closure_of_set env x slot decls vs a).
Proof.
  intros H. unfold traverse_closure_of_set.
  destruct (among slot (map fst (compact decls))); [ | exact H ].
  destruct (closures_of_set x slot (set_closures_of env x) (compact decls) a)
    as [closures b] eqn:E.
  pose proof (ag_closures_of_set x slot (set_closures_of env x)
                (compact decls) a H) as H1.
  rewrite E in H1. cbn [snd] in H1.
  exact (ag_record_set env _ _ _ b H1).
Qed.

Lemma ag_traverse_named (env : traverse_env) (x : variable)
    (kind : flambda_kind) (d : named) (a : acc) :
  plain_named kind d = true -> all_good a ->
  all_good (traverse_named env x d a).
Proof.
  intros Hpl H.
  destruct d as [s | p args | id vs | slot decls vs | w c | pf w c
                | mf mt c ]; cbn [traverse_named] in *.
  - apply ag_add; [ apply ag_note; exact H | ]. nog_tac.
  - apply ag_traverse_prim. exact H.
  - discriminate Hpl.
  - exact (ag_closure_of_set env x slot decls vs a H).
  - discriminate Hpl.
  - apply ag_accessor_fact. exact H.
  - apply ag_accessor_fact. exact H.
Qed.

(* The facts that [make_known_arity_apply_widget] gives the apply node. *)
Lemma known_widget_facts (env : traverse_env) (ap : apply_expr)
    (ret : list node) (exn : node) (a : acc) :
  ∃ w called,
    Fact_accessor called Field_code_id_of_call_witness w
    ∈ acc_facts (snd (make_known_arity_apply_widget env ap ret exn a))
    ∧ Fact_any_usage called
      ∈ acc_facts (snd (make_known_arity_apply_widget env ap ret exn a))
    ∧ (Fact_alias w (fst (make_known_arity_apply_widget env ap ret exn a))
       ∈ acc_facts (snd (make_known_arity_apply_widget env ap ret exn a))
       ∨ ∃ id, env_current_code_id env = Some id
               ∧ Fact_propagate (Node_code_id id) w
                   (fst (make_known_arity_apply_widget env ap ret exn a))
                 ∈ acc_facts
                     (snd (make_known_arity_apply_widget env ap ret exn a))).
Proof.
  unfold make_known_arity_apply_widget.
  destruct (fresh a) as [wit b] eqn:F1. destruct (fresh b) as [cal c] eqn:F2.
  destruct (fresh c) as [an d] eqn:F3. cbn [fst snd].
  exists wit, cal. unfold cond_alias.
  destruct (env_current_code_id env) as [id | ];
    cbn [acc_facts add_fact add_facts app]; (split; [ | split ]).
  - apply in_cons. apply in_or_app. left. apply in_or_app. right.
    apply in_or_app. right. right. left. reflexivity.
  - apply in_cons. apply in_or_app. left. apply in_or_app. right.
    apply in_or_app. right. right. right. left. reflexivity.
  - right. exists id. split; [ reflexivity | apply in_eq ].
  - apply in_cons. apply in_or_app. left. apply in_or_app. right.
    apply in_or_app. right. right. left. reflexivity.
  - apply in_cons. apply in_or_app. left. apply in_or_app. right.
    apply in_or_app. right. right. right. left. reflexivity.
  - left. apply in_eq.
Qed.

Lemma ag_known_widget (env : traverse_env) (ap : apply_expr)
    (ret : list node) (exn : node) (a : acc) :
  all_good a -> all_good (snd (make_known_arity_apply_widget env ap ret exn a)).
Proof.
  intros H. unfold make_known_arity_apply_widget.
  destruct (fresh a) as [wit b] eqn:F1. destruct (fresh b) as [cal c] eqn:F2.
  destruct (fresh c) as [an d] eqn:F3. cbn [snd].
  apply ag_cond_alias. apply ag_add; [ | nog_tac ].
  apply ag_notes. pose proof (ag_fresh _ (ag_fresh _ (ag_fresh a H))) as G0.
  rewrite F1 in G0. cbn [snd] in G0. rewrite F2 in G0. cbn [snd] in G0.
  rewrite F3 in G0. exact G0.
Qed.

Lemma ag_unknown_deps (ret : list node) (exn cal : node) :
  ∀ (gw : list (list simple * node)) (a : acc),
    all_good a -> all_good (unknown_arity_apply_deps ret exn cal gw a).
Proof.
  induction gw as [ | [first w] rest IH]; intros a H; [ exact H | ].
  cbn [unknown_arity_apply_deps].
  set (b := add_facts _ a).
  assert (Hb : all_good b) by (apply ag_add; [ exact H | nog_tac ]).
  destruct rest as [ | [f' nw] rest'].
  - apply ag_add; [ exact Hb | nog_tac ].
  - destruct (fresh b) as [v c] eqn:E. apply IH.
    apply ag_add; [ | nog_tac ].
    pose proof (ag_fresh b Hb) as G0. rewrite E in G0. exact G0.
Qed.

Lemma ag_unknown_widget (env : traverse_env) (ap : apply_expr)
    (ret : list node) (exn : node) (a : acc) :
  all_good a ->
  all_good (snd (make_unknown_arity_apply_widget env ap ret exn a)).
Proof.
  intros H. unfold make_unknown_arity_apply_widget.
  destruct (fresh a) as [cal b] eqn:F1.
  set (b1 := add_fact (Fact_any_usage cal) b).
  set (groups := at_least_one_group _).
  destruct (fresh_list (length groups) b1) as [ws c] eqn:F2.
  set (c1 := note_simples (ap_args ap) c).
  set (d := unknown_arity_apply_deps ret exn cal (combine groups ws) c1).
  destruct (fresh d) as [an d1] eqn:F3.
  assert (Hd1 : all_good d1).
  { pose proof (ag_fresh d) as G0. rewrite F3 in G0. apply G0.
    apply ag_unknown_deps. apply ag_notes.
    pose proof (ag_fresh_list (length groups) b1) as G1.
    rewrite F2 in G1. apply G1. apply ag_add; [ | nog_tac ].
    pose proof (ag_fresh a H) as G2. rewrite F1 in G2. exact G2. }
  destruct ws; [ exact Hd1 | apply ag_cond_alias; exact Hd1 ].
Qed.

Lemma incl_back (a a' : acc) :
  incl (acc_facts a') Lfin -> grows a a' -> incl (acc_facts a) Lfin.
Proof. intros H G0. eapply incl_tran; [ apply grows_facts; exact G0 | exact H ].
Qed.

Section Calls.

Variable env : traverse_env.
Hypothesis Henv : env_ok env.

Lemma ag_call_kind (ap : apply_expr) (exn : node) (ret : list node)
    (a : acc) :
  incl (acc_facts (traverse_call_kind env ap exn ret a)) Lfin ->
  all_good a -> all_good (traverse_call_kind env ap exn ret a).
Proof.
  intros Hinc H. unfold traverse_call_kind in *.
  set (b := note_simple (ap_callee ap) a) in *.
  assert (Hb : all_good b) by (apply ag_note; exact H).
  destruct (ap_call_kind ap) as [id | | o].
  - destruct (make_known_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E.
    pose proof (known_widget_facts env ap ret exn b) as Hw.
    pose proof (ag_known_widget env ap ret exn b Hb) as Hc.
    rewrite E in Hw, Hc. cbn [fst snd] in Hw, Hc.
    set (c1 := add_fact _ c) in *.
    assert (Gc1 : grows c1 (match env_should_preserve_direct_calls env with
                            | Preserve_yes => add_apply env id
                                (node_of_simple (ap_callee ap)) cw false c1
                            | Preserve_auto => add_apply env id
                                (node_of_simple (ap_callee ap)) cw true c1
                            | Preserve_no =>
                              if negb (among id (env_unit_code_ids env))
                              then add_apply env id
                                     (node_of_simple (ap_callee ap)) cw false c1
                              else c1
                            end)).
    { destruct (env_should_preserve_direct_calls env);
        try apply grows_add_apply.
      destruct (negb _); [ apply grows_add_apply | apply grows_refl ]. }
    pose proof (incl_back _ _ Hinc Gc1) as Hinc1.
    assert (Hc1 : all_good c1) by (apply ag_add; [ exact Hc | nog_tac ]).
    assert (Hin1 : ∀ g, g ∈ acc_facts
                     (add_fact (Fact_accessor cw known
                                  (node_of_simple (ap_callee ap))) c) ->
                   g ∈ Lfin) by exact Hinc1.
    assert (Hcf : not_made (node_of_simple (ap_callee ap))
                  ∧ callee_facts (node_of_simple (ap_callee ap))).
    { split; [ apply simple_not_made | ].
      destruct Hw as (w & called & H1 & H2 & H3).
      assert (Hin : ∀ g, g ∈ acc_facts c -> g ∈ Lfin)
        by (intros g Hg; apply Hin1; right; exact Hg).
      exists cw, w, called.
      split; [ apply Hin1; left; reflexivity | ].
      split; [ exact (Hin _ H1) | ]. split; [ exact (Hin _ H2) | ].
      destruct H3 as [H3 | (id0 & Eid & H3)];
        [ left; exact (Hin _ H3) | right ].
      exists id0. split; [ exact (Henv id0 Eid) | exact (Hin _ H3) ]. }
    destruct (env_should_preserve_direct_calls env);
      try destruct (negb _);
      first
        [ exact Hc1
        | apply ag_add_apply;
          [ exact Hc1
          | first [ intros Hf; discriminate Hf | intros _; exact Hcf ] ] ].
  - destruct (make_unknown_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E.
    pose proof (ag_unknown_widget env ap ret exn b Hb) as G0. rewrite E in G0.
    apply ag_add; [ exact G0 | nog_tac ].
  - destruct (make_known_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E.
    pose proof (ag_known_widget env ap ret exn b Hb) as G0. rewrite E in G0.
    apply ag_add; [ exact G0 | nog_tac ].
Qed.

Lemma ag_traverse_apply (ap : apply_expr) (a : acc) :
  incl (acc_facts (traverse_apply env ap a)) Lfin ->
  all_good a -> all_good (traverse_apply env ap a).
Proof.
  intros Hinc H. unfold traverse_apply in *.
  destruct (find_cont env (ap_continuation ap) _ a) as [rs b] eqn:K1.
  destruct (find_cont env (ap_exn_continuation ap) _ b) as [eps c] eqn:K2.
  assert (Hb : all_good b).
  { pose proof (ag_find_cont env (ap_continuation ap)
                  (length (unarize (ap_return_arity ap))) a H) as G0.
    rewrite K1 in G0. exact G0. }
  assert (Hc : all_good c).
  { pose proof (ag_find_cont env (ap_exn_continuation ap)
                  (Datatypes.S (length (ap_exn_extra_args ap))) b Hb) as G0.
    rewrite K2 in G0. exact G0. }
  destruct (match eps with
            | [] => fresh c
            | exn_param :: extra_params =>
              (exn_param,
               add_facts
                 (map (fun '(p, s) => Fact_alias p (node_of_simple s))
                    (combine extra_params (exn_extra_simples ap)))
                 (note_simples (exn_extra_simples ap) c))
            end) as [x d] eqn:E.
  assert (Hd : all_good d).
  { destruct eps as [ | p rest].
    - pose proof (ag_fresh c Hc) as G0. rewrite E in G0. exact G0.
    - injection E as <- <-. apply ag_add; [ apply ag_notes; exact Hc | ].
      nog_tac. }
  exact (ag_call_kind ap x rs d Hinc Hd).
Qed.

End Calls.

Lemma ag_apply_cont_deps (env : traverse_env) (ac : apply_cont) (a : acc) :
  all_good a -> all_good (apply_cont_deps env ac a).
Proof.
  intros H. unfold apply_cont_deps.
  destruct (find_cont env (ac_continuation ac) _ a) as [ps b] eqn:E.
  apply ag_add; [ | nog_tac ].
  apply ag_notes. pose proof (ag_find_cont env (ac_continuation ac)
                                (length (ac_args ac)) a H) as G0.
  rewrite E in G0. exact G0.
Qed.

Lemma ag_traverse_switch (env : traverse_env) (s : simple)
    (arms : list (Z * apply_cont)) (a : acc) :
  all_good a -> all_good (traverse_switch env s arms a).
Proof.
  intros H. unfold traverse_switch.
  generalize (cond_any_usage env s a) (ag_cond_any_usage env s a H).
  induction (Keyed.compact Z.eqb arms) as [ | [k ac] l IH]; intros b Hb;
    [ exact Hb | ].
  cbn [List.fold_left]. apply IH. apply ag_apply_cont_deps. exact Hb.
Qed.

Lemma ag_exn_handler (env : traverse_env) (h : continuation_handler)
    (a : acc) :
  all_good a -> all_good (exn_handler_deps env h a).
Proof.
  intros H. unfold exn_handler_deps. destruct h as [[ | p rest] md hb];
    [ exact H | ].
  destruct (hm_is_exn_handler md); [ | exact H ].
  apply ag_cond_any_usage. apply ag_add; [ exact H | nog_tac ].
Qed.

Lemma ag_fold_handlers (env : traverse_env)
    (hs : list (continuation * continuation_handler)) :
  (∀ k h, (k, h) ∈ hs -> ∀ a,
     incl (acc_facts (traverse_handler env h a)) Lfin -> all_good a ->
     all_good (traverse_handler env h a)) ->
  (∀ k h, (k, h) ∈ hs -> ∀ a, grows a (traverse_handler env h a)) ->
  ∀ a,
    incl (acc_facts (List.fold_left (fun a '(_, h) => traverse_handler env h a)
                       hs a)) Lfin ->
    all_good a ->
    all_good (List.fold_left (fun a '(_, h) => traverse_handler env h a) hs a).
Proof.
  intros Hstep Hgrow. induction hs as [ | [k h] hs IH]; intros a Hinc H;
    [ exact H | ].
  cbn [List.fold_left] in Hinc |- *.
  apply IH; [ intros k' h' Hin; apply (Hstep k' h'); right; exact Hin
            | intros k' h' Hin; apply (Hgrow k' h'); right; exact Hin
            | exact Hinc | ].
  apply (Hstep k h (or_introl eq_refl) a); [ | exact H ].
  apply (incl_back _ _ Hinc). apply grows_fold. intros a' [k' h'] Hin.
  exact (Hgrow k' h' (or_intror Hin) a').
Qed.

Lemma shape_traverse :
  (∀ e, plain_expr e = true -> ∀ env a,
     env_ok env ->
     incl (acc_facts (traverse env e a)) Lfin -> all_good a ->
     all_good (traverse env e a))
  ∧ (∀ h, plain_handler h = true -> ∀ env a,
       env_ok env ->
       incl (acc_facts (traverse_handler env h a)) Lfin -> all_good a ->
       all_good (traverse_handler env h a)).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> ∀ env a,
              env_ok env ->
              incl (acc_facts (traverse env e a)) Lfin -> all_good a ->
              all_good (traverse env e a))
           (fun h => plain_handler h = true -> ∀ env a,
              env_ok env ->
              incl (acc_facts (traverse_handler env h a)) Lfin ->
              all_good a -> all_good (traverse_handler env h a))).
  - intros x kind d body IH Hp env a Henv Hinc H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hn Hb].
    cbn [traverse] in Hinc |- *.
    apply (IH Hb env _ Henv Hinc).
    exact (ag_traverse_named env x kind d a Hn H).
  - intros bindings body _ _ Hp. discriminate Hp.
  - intros k h body IHh IH Hp env a Henv Hinc H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hh Hb].
    cbn [traverse] in Hinc |- *.
    set (b := traverse_handler env h a) in *.
    set (c := exn_handler_deps env h b) in *.
    assert (Gc : grows c (traverse (add_cont env k (handler_params h)) body c))
      by (apply (proj1 grows_traverse); exact Hb).
    apply (IH Hb (add_cont env k (handler_params h)) _ Henv Hinc).
    apply ag_exn_handler.
    apply (IHh Hh env a Henv); [ | exact H ].
    apply (incl_back b _ Hinc). eapply grows_trans; [ apply grows_exn_handler
                                                     | exact Gc ].
  - intros handlers body IHh IH Hp env a Henv Hinc H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hhs Hb].
    rewrite forallb_forall in Hhs.
    cbn [traverse] in Hinc |- *.
    destruct (add_rec_conts_fields env handlers) as (Ec & _).
    set (env' := add_rec_conts env handlers) in *.
    assert (Henv' : env_ok env')
      by (intros id Hid; apply Henv; rewrite <- Ec; exact Hid).
    set (fold0 := List.fold_left _ handlers a) in *.
    assert (Gb : grows fold0 (traverse env' body fold0))
      by (apply (proj1 grows_traverse); exact Hb).
    apply (IH Hb _ _ Henv' Hinc).
    assert (Hinc0 : incl (acc_facts fold0) Lfin)
      by exact (incl_back _ _ Hinc Gb).
    apply (ag_fold_handlers env' handlers); [ | | exact Hinc0 | exact H ].
    2: { intros k h Hin a0. apply (proj2 grows_traverse).
         exact (Hhs (k, h) Hin). }
    intros k h Hin a0 Hinc1 H0.
    exact (IHh k h Hin (Hhs (k, h) Hin) env' a0 Henv' Hinc1 H0).
  - intros ap _ env a Henv Hinc H. cbn [traverse] in Hinc |- *.
    exact (ag_traverse_apply env Henv ap a Hinc H).
  - intros ac _ env a _ _ H. cbn [traverse].
    exact (ag_apply_cont_deps env ac a H).
  - intros s arms _ env a _ _ H. cbn [traverse].
    exact (ag_traverse_switch env s arms a H).
  - intros _ env a _ _ H. exact H.
  - intros params md hb IH Hp env a Henv Hinc H.
    cbn [plain_handler] in Hp.
    cbn [traverse_handler] in Hinc |- *.
    exact (IH Hp env a Henv Hinc H).
Qed.

(* The code. *)
Lemma ag_known_witness (id : code_id) (ps rs : list node) (x : node)
    (a : acc) :
  all_good a ->
  all_good (snd (create_known_arity_call_witness id ps rs x a)).
Proof.
  intros H. unfold create_known_arity_call_witness.
  destruct (fresh a) as [w b] eqn:E. cbn [snd].
  apply ag_add; [ pose proof (ag_fresh a H) as G0; rewrite E in G0; exact G0
                | nog_tac ].
Qed.

Lemma ag_tupled_witnesses (id : code_id) (ps rs : list node) (x : node)
    (a : acc) :
  all_good a ->
  all_good (snd (create_unknown_arity_tupled_call_witnesses id ps rs x a)).
Proof.
  intros H. unfold create_unknown_arity_tupled_call_witnesses.
  destruct (fresh a) as [w b] eqn:E1. destruct (fresh b) as [u c] eqn:E2.
  destruct (fresh c) as [v d] eqn:E3. cbn [snd].
  apply ag_add; [ | nog_tac ].
  pose proof (ag_fresh _ (ag_fresh _ (ag_fresh a H))) as G0.
  rewrite E1 in G0. cbn [snd] in G0. rewrite E2 in G0. cbn [snd] in G0.
  rewrite E3 in G0. exact G0.
Qed.

Lemma ag_witness_deps (id : code_id) (rs : list node) (x : node) :
  ∀ (pw : list (list node * node)) (a : acc),
    all_good a -> all_good (unknown_arity_witness_deps id rs x pw a).
Proof.
  induction pw as [ | [first w] rest IH]; intros a H; [ exact H | ].
  cbn [unknown_arity_witness_deps].
  set (b := add_facts _ a).
  assert (Hb : all_good b) by (apply ag_add; [ exact H | nog_tac ]).
  destruct rest as [ | [f' nw] rest'].
  - apply ag_add; [ exact Hb | nog_tac ].
  - destruct (fresh b) as [v c] eqn:E. apply IH. apply ag_add; [ | nog_tac ].
    pose proof (ag_fresh b Hb) as G0. rewrite E in G0. exact G0.
Qed.

Lemma ag_unknown_witnesses (id : code_id) (t : bool) (ar : arity)
    (ps rs : list node) (x : node) (a : acc) :
  all_good a ->
  all_good (snd (create_unknown_arity_call_witnesses id t ar ps rs x a)).
Proof.
  intros H. unfold create_unknown_arity_call_witnesses.
  destruct t; [ exact (ag_tupled_witnesses id ps rs x a H) | ].
  unfold create_unknown_arity_non_tupled_call_witnesses.
  destruct (fresh_list _ a) as [ws b] eqn:E. cbn [snd].
  apply ag_witness_deps.
  match type of E with
  | fresh_list ?n _ = _ =>
    pose proof (ag_fresh_list n a H) as G0; rewrite E in G0; exact G0
  end.
Qed.

Lemma ag_prepare_code (id : code_id) (c : code) (a : acc) :
  all_good a -> all_good (prepare_code id c a).
Proof.
  intros H. unfold prepare_code.
  destruct (fresh_list (length (code_result_kinds c)) a) as [rs b1] eqn:E1.
  destruct (fresh b1) as [x b2] eqn:E2.
  destruct (fresh b2) as [m b3] eqn:E3.
  destruct (fresh_list (length (code_params_kinds c)) b3) as [ps b4] eqn:E4.
  destruct (create_known_arity_call_witness id ps rs x b4) as [k b5] eqn:E5.
  destruct (create_unknown_arity_call_witnesses id (code_is_tupled c)
              (code_params_arity c) ps rs x b5) as [us b6] eqn:E6.
  apply ag_add_code_dep. apply ag_add; [ | nog_tac ].
  pose proof (ag_unknown_witnesses id (code_is_tupled c) (code_params_arity c)
                ps rs x b5) as G6. rewrite E6 in G6. apply G6.
  pose proof (ag_known_witness id ps rs x b4) as G5. rewrite E5 in G5.
  apply G5.
  pose proof (ag_fresh_list (length (code_params_kinds c)) b3) as G4.
  rewrite E4 in G4. apply G4.
  pose proof (ag_fresh b2) as G3. rewrite E3 in G3. apply G3.
  pose proof (ag_fresh b1) as G2. rewrite E2 in G2. apply G2.
  pose proof (ag_fresh_list (length (code_result_kinds c)) a H) as G1.
  rewrite E1 in G1. exact G1.
Qed.

Lemma ag_traverse_code (env : traverse_env) (id : code_id) (c : code)
    (a : acc) :
  plain_expr (code_body c) = true -> ok id ->
  incl (acc_facts (traverse_code env id c a)) Lfin -> all_good a ->
  all_good (traverse_code env id c a).
Proof.
  destruct c as [params mc ret exn md body].
  cbn [code_body traverse_code]. intros Hp Hok Hinc H.
  destruct (lookup id (acc_code_deps a)) as [cd | ]; [ | exact H ].
  apply (proj1 shape_traverse body Hp (code_env env id ret exn cd) _);
    [ | exact Hinc | ].
  - intros id' Hid. cbn in Hid. injection Hid as E. subst. exact Hok.
  - apply ag_add; [ exact H | nog_tac ].
Qed.

Lemma ag_prepare_bindings (bs : list static_binding) :
  ∀ a, all_good a ->
    all_good (List.fold_left (fun a b => prepare_binding b a) bs a).
Proof.
  induction bs as [ | b bs IH]; intros a H; [ exact H | ].
  cbn [List.fold_left]. apply IH.
  destruct b as [id c | id | s k]; cbn [prepare_binding]; try exact H.
  exact (ag_prepare_code id c a H).
Qed.

Lemma ag_traverse_bindings (env : traverse_env) (bs : list static_binding) :
  (∀ id c, Bind_code id c ∈ bs -> plain_expr (code_body c) = true ∧ ok id) ->
  (∀ s k, Bind_symbol s k ∉ bs) ->
  ∀ a,
    incl (acc_facts (List.fold_left (fun a b => traverse_binding env b a) bs
                       a)) Lfin ->
    all_good a ->
    all_good (List.fold_left (fun a b => traverse_binding env b a) bs a).
Proof.
  intros Hpl Hns. induction bs as [ | b bs IH]; intros a Hinc H;
    [ exact H | ].
  cbn [List.fold_left] in Hinc |- *.
  apply IH; [ intros id c Hin; apply (Hpl id c); right; exact Hin
            | intros s k Hin; apply (Hns s k); right; exact Hin
            | exact Hinc | ].
  destruct b as [id c | id | s k]; cbn [traverse_binding] in *; try exact H.
  destruct (Hpl id c (or_introl eq_refl)) as [Hb Hok].
  apply (ag_traverse_code env id c a Hb Hok); [ | exact H ].
  apply (incl_back _ _ Hinc). apply grows_fold. intros a' b' Hb'.
  destruct b' as [id' c' | id' | s' k']; cbn [traverse_binding];
    try apply grows_refl.
  exact (grows_traverse_code env id' c' a'
           (proj1 (Hpl id' c' (or_intror Hb')))).
Qed.

(* The delayed deps. *)
Lemma apply_dep_facts_good (cds : finite_map code_dep) (d : apply_dep)
    (g : fact) :
  g ∈ apply_dep_facts cds d -> good g.
Proof.
  unfold apply_dep_facts.
  destruct (lookup _ cds);
    [ | destruct (ad_function_containing_apply_expr d) ];
    intros Hg; repeat (destruct Hg as [<- | Hg]); try destruct Hg;
    try exact I; unfold alias_for_caller;
    destruct (ad_function_containing_apply_expr d); exact I.
Qed.

Lemma ag_add_closure_dep (cds : finite_map code_dep) (d : closure_dep)
    (a : acc) :
  all_good a -> all_good (add_closure_dep cds d a).
Proof.
  intros H. unfold add_closure_dep.
  destruct (lookup (cld_closure_code_id d) cds) as [cd | ].
  - apply ag_add; [ exact H | ]. intros g [<- | [<- | Hg]];
      [ exact I | exact I | ].
    destruct (cd_unknown_arity_call_witnesses cd); [ destruct Hg | ].
    destruct Hg as [<- | []]. exact I.
  - destruct (fresh a) as [w b] eqn:E.
    apply ag_add; [ pose proof (ag_fresh a H) as G0; rewrite E in G0;
                    exact G0 | nog_tac ].
Qed.

Lemma ag_fold_closure_deps (cds : finite_map code_dep)
    (l : list closure_dep) :
  ∀ c, all_good c ->
    all_good (List.fold_left (fun a d => add_closure_dep cds d a) l c).
Proof.
  induction l as [ | d l IH]; intros c Hc; [ exact Hc | ].
  cbn [List.fold_left]. apply IH. apply ag_add_closure_dep. exact Hc.
Qed.

Lemma ag_resolve (syms : list symbol) (a : acc) :
  all_good a -> all_good (resolve_delayed_deps syms a).
Proof.
  intros H. unfold resolve_delayed_deps.
  set (cds := acc_code_deps a).
  set (b := add_facts (flat_map (apply_dep_facts cds) (acc_apply_deps a)) a).
  assert (Hb : all_good b).
  { apply ag_add; [ exact H | ]. intros g Hg.
    apply in_flat_map in Hg as (d & _ & Hg).
    exact (apply_dep_facts_good _ _ _ Hg). }
  apply ag_add; [ | nog_tac ].
  exact (ag_fold_closure_deps cds (acc_closure_deps b) b Hb).
Qed.

End Shape.

(* ======================================================================== *)
(* The first rebuilt unit                                                   *)
(* ======================================================================== *)

Lemma ag_start (Lfin : list fact) (ok : code_id -> Prop) :
  all_good Lfin ok start_acc.
Proof.
  intros g Hg. cbn in Hg. destruct Hg as [<- | [<- | []]]; exact I.
Qed.

(* The body of rebuilt code of the class is of the class. *)
Lemma rebuilt_code_plain (F : facts) (sol : solution) (pdc : bool)
    (ucids : list code_id) (ff : positive) (id : code_id) (c : code) :
  plain_expr (code_body c) = true ->
  plain_expr (code_body (rebuild_code F sol pdc ucids ff None id c)) = true.
Proof.
  destruct c as [params mc ret exn md body]. cbn [code_body rebuild_code].
  intros H. destruct (existsb _ _); [ reflexivity | ].
  refine (proj1 (proj1 (rebuilt_plain F sol pdc ucids ff) body H _ _)).
  reflexivity.
Qed.

(* The traversal of a unit made of code of the class whose code ids are
   [ok] and of a term of the class, or of a term of the class, gives good
   facts. *)
Lemma unit_good (flag : reaper_preserve_direct_calls) (u : unit_interface)
    (e1 : expr) (ok : code_id -> Prop) :
  (∃ bs1 body1,
     e1 = Let_static bs1 body1 ∧ plain_expr body1 = true
     ∧ (∀ id c, Bind_code id c ∈ bs1 ->
          plain_expr (code_body c) = true ∧ ok id)
     ∧ (∀ s k, Bind_symbol s k ∉ bs1))
  ∨ plain_expr e1 = true ->
  all_good
    (acc_facts (unit_end (static_names symbols_of_binding e1)
                  (traverse (unit_env flag u e1) e1 start_acc)))
    ok
    (unit_end (static_names symbols_of_binding e1)
       (traverse (unit_env flag u e1) e1 start_acc)).
Proof.
  intros Hsh.
  assert (Hend : ∀ L syms a, all_good L ok a ->
                 all_good L ok (unit_end syms a)).
  { intros L syms a H. unfold unit_end. apply ag_resolve.
    apply ag_add; [ exact H | intros g [<- | []]; exact I ]. }
  destruct Hsh as [(bs1 & body1 & -> & P1 & Hcode & Hns) | P1].
  - assert (Hnos : forallb no_symbol bs1 = true).
    { apply forallb_forall. intros b0 Hb0.
      destruct b0 as [id0 c0 | id0 | s0 k0]; [ reflexivity | reflexivity | ].
      exfalso. exact (Hns s0 k0 Hb0). }
    set (syms := static_names symbols_of_binding (Let_static bs1 body1)).
    set (env1 := unit_env flag u (Let_static bs1 body1)).
    cbn [traverse].
    rewrite (static_fold_id env1 bs1 Hnos).
    set (P0 := List.fold_left (fun a b => prepare_binding b a) bs1 start_acc).
    set (B0 := List.fold_left (fun a b => traverse_binding env1 b a) bs1 P0).
    set (C0 := traverse env1 body1 B0).
    assert (G1 : grows B0 C0) by (apply (proj1 grows_traverse); exact P1).
    assert (I3 : incl (acc_facts C0) (acc_facts (unit_end syms C0)))
      by apply grows_facts, grows_unit_end.
    assert (Henv1 : env_ok ok env1) by (intros id Hid; discriminate Hid).
    apply Hend.
    apply (proj1 (shape_traverse _ ok) body1 P1 env1 B0 Henv1 I3).
    apply (ag_traverse_bindings _ ok env1 bs1 Hcode Hns).
    + eapply incl_tran; [ apply grows_facts; exact G1 | exact I3 ].
    + apply ag_prepare_bindings. apply ag_start.
  - set (syms := static_names symbols_of_binding e1).
    set (env := unit_env flag u e1).
    assert (I3 : incl (acc_facts (traverse env e1 start_acc))
                   (acc_facts (unit_end syms (traverse env e1 start_acc))))
      by apply grows_facts, grows_unit_end.
    assert (Henv : env_ok ok env) by (intros id Hid; discriminate Hid).
    apply Hend.
    apply (proj1 (shape_traverse _ ok) e1 P1 env start_acc Henv I3).
    apply ag_start.
Qed.

(* The facts of the traversal of the first rebuild of a unit of the class
   are good, where the code ids that the traversal may be in are those
   with a use. *)
Theorem rebuilt_callee_facts (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (F : facts) (sol : solution)
    (pdc : bool) :
  plain_unit e = true ->
  ∃ L1, traverse_unit flag u (rebuild_unit F sol pdc e) = facts_of_list L1
    ∧ ∀ g, g ∈ L1 ->
        good L1 (fun id => s_has_usage sol (Node_code_id id) = true) g.
Proof.
  intros Hpu. unfold rebuild_unit.
  set (ok := fun id => s_has_usage sol (Node_code_id id) = true).
  assert (Hsh : ∀ ucids ff,
    (∃ bs1 body1,
       rebuild_expr F sol pdc ucids ff None empty_env e
       = Let_static bs1 body1
       ∧ plain_expr body1 = true
       ∧ (∀ id c, Bind_code id c ∈ bs1 ->
            plain_expr (code_body c) = true ∧ ok id)
       ∧ (∀ s k, Bind_symbol s k ∉ bs1))
    ∨ plain_expr (rebuild_expr F sol pdc ucids ff None empty_env e) = true).
  { intros ucids ff.
    destruct (plain_unit_cases e Hpu)
      as [(bs & body & -> & Hpb & _ & Hb) | Hplain].
    - left. exists (map (rbind F sol pdc ucids ff) bs),
        (rebuild_expr F sol pdc ucids ff None (bind_variables empty_env [])
           body).
      split.
      { rewrite <- (rebuild_bindings_plain F sol pdc ucids ff empty_env bs
                      Hpb).
        reflexivity. }
      split; [ exact (proj1 (proj1 (rebuilt_plain F sol pdc ucids ff) body Hb
                                (bind_variables empty_env []) eq_refl)) | ].
      split.
      + intros id c Hin. apply in_map_iff in Hin as (b0 & Eb & Hb0).
        rewrite forallb_forall in Hpb. specialize (Hpb b0 Hb0).
        destruct b0 as [id0 c0 | id0 | s0 k0]; cbn [rbind] in Eb;
          [ | discriminate Eb | discriminate Hpb ].
        unfold is_code_id_used in Eb.
        destruct (s_has_usage sol (Node_code_id id0)) eqn:Eu;
          [ | discriminate Eb ].
        injection Eb as <- <-. split; [ | exact Eu ].
        apply rebuilt_code_plain. exact Hpb.
      + intros s k Hin.
        pose proof (rbind_no_symbol F sol pdc ucids ff bs Hpb) as Hn.
        rewrite forallb_forall in Hn. specialize (Hn _ Hin).
        discriminate Hn.
    - right. exact (proj1 (proj1 (rebuilt_plain F sol pdc ucids ff) e Hplain
                             empty_env eq_refl)). }
  match goal with
  | |- context [rebuild_expr F sol pdc ?ucids ?ff None empty_env e] =>
    pose proof (Hsh ucids ff) as Hsh1;
    set (e1 := rebuild_expr F sol pdc ucids ff None empty_env e) in *
  end.
  exists (acc_facts (unit_end (static_names symbols_of_binding e1)
                       (traverse (unit_env flag u e1) e1 start_acc))).
  split; [ exact (traverse_unit_eq flag u e1) | ].
  exact (unit_good flag u e1 ok Hsh1).
Qed.

(* The same, on the tables of the facts. *)
Theorem rebuilt_callees (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (F : facts) (sol : solution)
    (pdc : bool) :
  plain_unit e = true ->
  let F1 := traverse_unit flag u (rebuild_unit F sol pdc e) in
  ∀ c t f, (c, t, f) ∈ f_alias_if_any_source F1 ->
    not_made c
    ∧ ∃ aw w called,
        (aw, known, c) ∈ f_accessor F1
        ∧ (called, Field_code_id_of_call_witness, w) ∈ f_accessor F1
        ∧ called ∈ f_any_usage F1
        ∧ ((w, aw) ∈ f_alias F1
           ∨ ∃ id, s_has_usage sol (Node_code_id id) = true
                   ∧ (Node_code_id id, w, aw) ∈ f_propagate F1).
Proof.
  intros Hpu F1 c t f Hin.
  destruct (rebuilt_callee_facts flag u e F sol pdc Hpu) as (L1 & E & Hg).
  unfold F1 in *. rewrite E in Hin |- *.
  apply fol_alias_if_any_source in Hin.
  destruct (Hg _ Hin) as [Hm (aw & w & called & H1 & H2 & H3 & H4)].
  split; [ exact Hm | ]. exists aw, w, called.
  split; [ apply fol_accessor; exact H1 | ].
  split; [ apply fol_accessor; exact H2 | ].
  split; [ apply fol_any_usage; exact H3 | ].
  destruct H4 as [H4 | (id & Hid & H4)]; [ left; apply fol_alias; exact H4
                                         | right ].
  exists id. split; [ exact Hid | apply fol_propagate; exact H4 ].
Qed.
