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

(* Every node given a parameter in the facts of the traversal gives, as a
   witness of code, the code id of the code, which has any source
   ([param_inv_traverse_unit]); so it has a source in tables closed under
   the rules (FlambdaReaperUnboxingRefinesWithin15Proofs.v). Nothing here
   needs review.

   A copy of the steps of FlambdaReaperCallingConventionsProofs.v
   ([wstep]) with the invariant [param_inv] in place of [wci_inv]: every
   step of the traversal adds facts with no parameter fact
   ([param_step_clean]), but the preparation of code, whose parameter
   facts are at witnesses that give its code id in the facts it adds, with
   the code id an any source ([param_step_prepare_code]). *)

From Stdlib Require Import ZArith List Bool Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaModel FlambdaMapSpec
  FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperCallingConventions.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperCallingConventionsProofs.
Import ListNotations.

(* The parameter facts of an accumulator have bases that give a code id
   that has any source. *)
Definition param_inv (a : acc) : Prop :=
  ∀ b i t, Fact_parameter b i t ∈ acc_facts a ->
    ∃ id,
      Fact_constructor b Field_code_id_of_call_witness (Node_code_id id)
      ∈ acc_facts a
      ∧ Fact_any_source (Node_code_id id) ∈ acc_facts a.

(* A step of the traversal keeps the facts and [param_inv]. *)
Definition param_step (a a' : acc) : Prop :=
  incl (acc_facts a) (acc_facts a') ∧ (param_inv a -> param_inv a').

Lemma param_step_refl (a : acc) : param_step a a.
Proof. split; [ apply incl_refl | auto ]. Qed.

Lemma param_step_trans (a a' a'' : acc) :
  param_step a a' -> param_step a' a'' -> param_step a a''.
Proof.
  intros [H1 H2] [H3 H4]. split; [ exact (incl_tran H1 H3) | auto ].
Qed.

Definition no_par (l : list fact) : Prop :=
  ∀ b i t, ~ Fact_parameter b i t ∈ l.

(* Facts added with no parameter fact. *)
Lemma param_step_clean (a a' : acc) (l : list fact) :
  acc_facts a' = l ++ acc_facts a ->
  (acc_next a <= acc_next a')%positive -> no_par l -> param_step a a'.
Proof.
  intros Hf _ Hl. split.
  - rewrite Hf. intros x Hx. apply in_or_app. right. exact Hx.
  - intros Hinv b i t Hin. rewrite Hf in Hin |- *.
    apply in_app_or in Hin as [Hin | Hin]; [ destruct (Hl b i t Hin) | ].
    destruct (Hinv b i t Hin) as (id & H1 & H2). exists id.
    split; apply in_or_app; right; assumption.
Qed.

Lemma param_step_same (a a' : acc) :
  acc_facts a' = acc_facts a -> (acc_next a <= acc_next a')%positive ->
  param_step a a'.
Proof.
  intros Hf Hle. apply (param_step_clean a a' []); [ exact Hf | exact Hle | ].
  intros b i t [].
Qed.

Lemma param_step_add_facts (l : list fact) (a : acc) :
  no_par l -> param_step a (add_facts l a).
Proof.
  intros Hl.
  apply (param_step_clean _ _ l); [ reflexivity | cbn; lia | exact Hl ].
Qed.

Ltac par_split H :=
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
  end.

Ltac par_close H :=
  repeat match goal with y : prod _ _ |- _ => destruct y end;
  cbn in H; try congruence.

Ltac no_par_tac :=
  let b := fresh "b" in let i := fresh "i" in let t := fresh "t" in
  let H := fresh "H" in
  intros b i t H; par_split H; par_close H.

Lemma param_step_fresh (a : acc) : param_step a (snd (fresh a)).
Proof. apply param_step_same; cbn; [ reflexivity | lia ]. Qed.

Lemma fresh_list_spec (n : nat) (a : acc) :
  acc_facts (snd (fresh_list n a)) = acc_facts a
  ∧ (acc_next a <= acc_next (snd (fresh_list n a)))%positive
  ∧ ∀ x, x ∈ fst (fresh_list n a) ->
      ∃ m, x = Node_made m ∧ (acc_next a <= m)%positive
           ∧ (m < acc_next (snd (fresh_list n a)))%positive.
Proof.
  revert a. induction n as [ | n IH]; intros a; cbn [fresh_list].
  - cbn. split; [ reflexivity | split; [ lia | intros x [] ] ].
  - destruct (fresh a) as [x a1] eqn:E1.
    assert (Hf1 : acc_facts a1 = acc_facts a
                  ∧ acc_next a1 = Pos.succ (acc_next a)
                  ∧ x = Node_made (acc_next a)).
    { unfold fresh in E1. injection E1 as <- <-. cbn. auto. }
    destruct Hf1 as (Hf1 & Hn1 & ->).
    destruct (IH a1) as (H1 & H2 & H3).
    destruct (fresh_list n a1) as [xs a2] eqn:E2. cbn [fst snd] in *.
    split; [ congruence | split; [ lia | ] ].
    intros y [<- | Hy].
    + exists (acc_next a). split; [ reflexivity | lia ].
    + destruct (H3 y Hy) as (m & -> & Hm1 & Hm2). exists m.
      split; [ reflexivity | lia ].
Qed.

Lemma param_step_fresh_list (n : nat) (a : acc) :
  param_step a (snd (fresh_list n a)).
Proof.
  destruct (fresh_list_spec n a) as (H1 & H2 & _).
  apply param_step_same; assumption.
Qed.

Lemma param_step_note_simple (s : simple) (a : acc) :
  param_step a (note_simple s a).
Proof. destruct s; apply param_step_same; cbn; (reflexivity || lia). Qed.

Lemma param_step_fold {A : Type} (f : acc -> A -> acc) (l : list A) (a : acc) :
  (∀ x a, x ∈ l -> param_step a (f a x)) -> param_step a (List.fold_left f l a).
Proof.
  revert a. induction l as [ | x l IH]; intros a H; cbn.
  - apply param_step_refl.
  - eapply param_step_trans; [ apply H; left; reflexivity | ].
    apply IH. intros y b Hy. apply H. right. exact Hy.
Qed.

Lemma param_step_note_simples (l : list simple) (a : acc) :
  param_step a (note_simples l a).
Proof. apply param_step_fold. intros s b _. apply param_step_note_simple. Qed.

Lemma param_step_push_apply_dep (d : apply_dep) (a : acc) :
  param_step a (push_apply_dep d a).
Proof. apply param_step_same; cbn; [ reflexivity | lia ]. Qed.

Lemma param_step_push_closure_dep (d : closure_dep) (a : acc) :
  param_step a (push_closure_dep d a).
Proof. apply param_step_same; cbn; [ reflexivity | lia ]. Qed.

Lemma param_step_add_code_dep (id : code_id) (cd : code_dep) (a : acc) :
  param_step a (add_code_dep id cd a).
Proof. apply param_step_same; cbn; [ reflexivity | lia ]. Qed.

Create HintDb par discriminated.
#[local] Hint Resolve param_step_fresh param_step_fresh_list
  param_step_note_simple
  param_step_note_simples param_step_push_apply_dep param_step_push_closure_dep
  param_step_add_code_dep : par.

(* A chain of steps, from the last. *)
Ltac wauto :=
  cbv zeta;
  match goal with
  | |- param_step ?a ?a => apply param_step_refl
  | |- param_step ?a (snd (?x, ?y)) => change (param_step a y); wauto
  | |- param_step ?a (add_facts ?l ?b) =>
    apply (param_step_trans a b);
      [ wauto | apply param_step_add_facts; no_par_tac ]
  | |- param_step ?a (add_fact ?f ?b) =>
    apply (param_step_trans a b);
      [ wauto | apply param_step_add_facts; no_par_tac ]
  | |- param_step ?a (snd (match ?t with _ => _ end)) =>
    lazymatch type of t with
    | (_ * acc)%type =>
      let Hs := fresh "Hs" in
      assert (Hs : param_step a (snd t)) by wauto;
      let x := fresh "x" in let b := fresh "b" in let E := fresh "E" in
      destruct t as [x b] eqn:E; try rewrite E in Hs; cbn [snd] in Hs;
      apply (param_step_trans a b); [ exact Hs | wauto ]
    | _ => destruct t; wauto
    end
  | |- param_step ?a (match ?t with _ => _ end) =>
    lazymatch type of t with
    | (_ * acc)%type =>
      let Hs := fresh "Hs" in
      assert (Hs : param_step a (snd t)) by wauto;
      let x := fresh "x" in let b := fresh "b" in let E := fresh "E" in
      destruct t as [x b] eqn:E; try rewrite E in Hs; cbn [snd] in Hs;
      apply (param_step_trans a b); [ exact Hs | wauto ]
    | _ => destruct t; wauto
    end
  | |- param_step ?a (snd (?g ?b)) =>
    apply (param_step_trans a b); [ wauto | solve [ eauto with par ] ]
  | |- param_step ?a (?g ?b) =>
    apply (param_step_trans a b); [ wauto | solve [ eauto with par ] ]
  end.

Lemma param_step_cond_any_usage (env : traverse_env) (s : simple) (a : acc) :
  param_step a (cond_any_usage env s a).
Proof. unfold cond_any_usage. wauto. Qed.

Lemma param_step_cond_alias (env : traverse_env) (from to_ : node) (a : acc) :
  param_step a (cond_alias env from to_ a).
Proof. unfold cond_alias. wauto. Qed.

Lemma param_step_find_cont (env : traverse_env) (k : continuation) (n : nat)
    (a : acc) :
  param_step a (snd (find_cont env k n a)).
Proof. unfold find_cont. wauto. Qed.

#[local] Hint Resolve param_step_cond_any_usage param_step_cond_alias
  param_step_find_cont
  : par.

Lemma param_step_block_deps (base : node) (fields : list simple) (a : acc) :
  param_step a (block_deps base fields a).
Proof. unfold block_deps. wauto. Qed.

#[local] Hint Resolve param_step_block_deps : par.

Lemma param_step_traverse_prim (env : traverse_env) (x : variable) (p : prim)
    (args : list simple) (a : acc) :
  param_step a (traverse_prim env x p args a).
Proof.
  unfold traverse_prim.
  destruct p as [ u | b | v | h | r ]; [ destruct u | destruct b | destruct v
    | destruct h | destruct r ]; wauto.
Qed.

Lemma param_step_record_set (env : traverse_env)
    (closures : list (node * option code_id))
    (function_slots : list (function_slot * node))
    (value_slots : list (value_slot * simple)) (a : acc) :
  param_step a (record_set_of_closures_deps env closures function_slots
             value_slots a).
Proof.
  unfold record_set_of_closures_deps. apply param_step_fold.
  intros [base code] b _. wauto.
Qed.

Lemma param_step_closures_of_set (x : variable) (slot : function_slot)
    (others : list (function_slot * variable))
    (function_decls : list (function_slot * code_id)) (a : acc) :
  param_step a (snd (closures_of_set x slot others function_decls a)).
Proof.
  revert a. induction function_decls as [ | [f id] decls IH]; intros a;
    cbn [closures_of_set].
  - apply param_step_refl.
  - destruct (if Pos.eqb f slot then _ else _) as [name b] eqn:E.
    assert (Hb : param_step a b).
    { destruct (Pos.eqb f slot);
        [ injection E as _ <-; apply param_step_refl | ].
      destruct (lookup f others);
        [ injection E as _ <-; apply param_step_refl | ].
      pose proof (param_step_fresh a) as H. rewrite E in H. exact H. }
    specialize (IH b).
    destruct (closures_of_set x slot others decls b) as [rest c].
    exact (param_step_trans _ _ _ Hb IH).
Qed.

#[local] Hint Resolve param_step_traverse_prim param_step_record_set
  param_step_closures_of_set : par.

Lemma param_step_traverse_named (env : traverse_env) (x : variable)
    (defining_expr : named) (a : acc) :
  param_step a (traverse_named env x defining_expr a).
Proof.
  unfold traverse_named, traverse_closure_of_set.
  destruct defining_expr; wauto.
Qed.

Lemma param_step_traverse_static_binding (env : traverse_env)
    (binding : static_binding) (a : acc) :
  param_step a (traverse_static_binding env binding a).
Proof.
  unfold traverse_static_binding, boxed_number_facts.
  destruct binding as [ | | s const]; [ wauto | wauto | ].
  destruct const; wauto.
Qed.

(* ------------------------------------------------------------------------ *)
(* The preparation of code                                                  *)
(* ------------------------------------------------------------------------ *)

(* Every parameter fact of [l] has its base give the code id [id] in
   [l]. *)
Definition wit_ok (id : code_id) (l : list fact) : Prop :=
  ∀ b i t, Fact_parameter b i t ∈ l ->
    Fact_constructor b Field_code_id_of_call_witness (Node_code_id id) ∈ l.

Lemma wit_ok_app (id : code_id) (l l' : list fact) :
  wit_ok id l -> wit_ok id l' -> wit_ok id (l ++ l').
Proof.
  intros H H' b i t Hin. apply in_app_or in Hin as [Hin | Hin];
    apply in_or_app;
    [ left; exact (H _ _ _ Hin) | right; exact (H' _ _ _ Hin) ].
Qed.

Lemma wit_ok_no_par (id : code_id) (l : list fact) :
  no_par l -> wit_ok id l.
Proof. intros H b i t Hin. destruct (H b i t Hin). Qed.

(* The facts of a witness of code [id] with its parameters [ps]. *)
Lemma wit_ok_group (id : code_id) (w : node) (ps : list node) (l : list fact) :
  (∀ f, f ∈ l -> ∀ b i t, f <> Fact_parameter b i t) ->
  wit_ok id
    (map (fun '(i, p) => Fact_parameter w i p) (indexed ps)
     ++ l ++ [Fact_constructor w Field_code_id_of_call_witness
                (Node_code_id id)]).
Proof.
  intros Hl b i t Hin.
  apply in_or_app. right. apply in_or_app. right.
  apply in_app_or in Hin as [Hin | Hin].
  - apply in_map_iff in Hin as ([i' p] & Heq & _). cbv beta iota in Heq.
    injection Heq as <- _ _. left. reflexivity.
  - apply in_app_or in Hin as [Hin | [Hin | []]];
      [ destruct (Hl _ Hin b i t eq_refl) | discriminate Hin ].
Qed.

Lemma facts_fresh (a : acc) : acc_facts (snd (fresh a)) = acc_facts a.
Proof. reflexivity. Qed.

Lemma known_witness_facts (id : code_id) (params returns : list node)
    (exn : node) (a : acc) :
  ∃ l,
    acc_facts (snd (create_known_arity_call_witness id params returns exn a))
    = l ++ acc_facts a ∧ wit_ok id l.
Proof.
  unfold create_known_arity_call_witness. cbn [fresh snd].
  eexists. split; [ cbn [acc_facts add_facts]; reflexivity | ].
  intros b i t Hin.
  apply in_app_or in Hin as [Hin | Hin].
  - apply in_map_iff in Hin as ([i' p] & Heq & _). cbv beta iota in Heq.
    injection Heq as <- _ _.
    apply in_or_app. right. apply in_or_app. right. right. left. reflexivity.
  - apply in_app_or in Hin as [Hin | Hin].
    + apply in_map_iff in Hin as ([i' r] & Heq & _). cbv beta iota in Heq.
      discriminate Heq.
    + destruct Hin as [Hin | [Hin | []]]; discriminate Hin.
Qed.

Lemma tupled_witness_facts (id : code_id) (params returns : list node)
    (exn : node) (a : acc) :
  ∃ l,
    acc_facts
      (snd (create_unknown_arity_tupled_call_witnesses id params returns exn
              a))
    = l ++ acc_facts a ∧ wit_ok id l.
Proof.
  unfold create_unknown_arity_tupled_call_witnesses. cbn [fresh snd].
  eexists. split; [ cbn [acc_facts add_facts]; reflexivity | ].
  intros b i t Hin.
  apply in_app_or in Hin as [Hin | Hin].
  - apply in_map_iff in Hin as ([i' r] & Heq & _). cbv beta iota in Heq.
    discriminate Heq.
  - apply in_app_or in Hin as [Hin | Hin].
    + destruct Hin as [Hin | [Hin | [Hin | []]]]; try discriminate Hin.
      injection Hin as <- _ _.
      apply in_or_app. right. apply in_or_app. left. right. left.
      reflexivity.
    + apply in_app_or in Hin as [Hin | Hin].
      * apply in_map_iff in Hin as ([i' p] & Heq & _). cbv beta iota in Heq.
        discriminate Heq.
      * destruct Hin as [Hin | [Hin | []]]; discriminate Hin.
Qed.

Lemma unknown_deps_facts (id : code_id) (returns : list node) (exn : node) :
  ∀ (pw : list (list node * node)) (a : acc),
    ∃ l,
      acc_facts (unknown_arity_witness_deps id returns exn pw a)
      = l ++ acc_facts a ∧ wit_ok id l.
Proof.
  induction pw as [ | [first witness] rest IH]; intros a;
    cbn [unknown_arity_witness_deps].
  - exists []. split; [ reflexivity | intros b i t [] ].
  - assert (Hg : wit_ok id
                   (map (fun '(i, p) => Fact_parameter witness i p)
                      (indexed first)
                    ++ [] ++ [Fact_constructor witness
                                Field_code_id_of_call_witness
                                (Node_code_id id)]))
      by (apply wit_ok_group; intros f []).
    destruct rest as [ | [g nw] rest'].
    + eexists. split;
        [ cbn [acc_facts add_facts]; rewrite app_assoc; reflexivity | ].
      apply wit_ok_app; [ | exact Hg ].
      apply wit_ok_no_par. intros b i t Hin.
      destruct Hin as [Hin | Hin]; [ discriminate Hin | ].
      apply in_map_iff in Hin as ([i' r] & Heq & _). cbv beta iota in Heq.
      discriminate Heq.
    + cbn [fresh]. cbv zeta.
      match goal with
      | |- context [unknown_arity_witness_deps id returns exn _ ?t] =>
        destruct (IH t) as (l & Hl & Hok)
      end.
      eexists. split.
      * rewrite Hl. cbn [acc_facts add_facts].
        rewrite (app_assoc l), (app_assoc (l ++ _)). reflexivity.
      * apply wit_ok_app; [ apply wit_ok_app; [ exact Hok | ] | exact Hg ].
        apply wit_ok_no_par. intros b i t Hin.
        destruct Hin as [Hin | [Hin | []]]; discriminate Hin.
Qed.

Lemma unknown_witnesses_facts (id : code_id) (is_tupled : bool)
    (params_arity : arity) (params returns : list node) (exn : node)
    (a : acc) :
  ∃ l,
    acc_facts
      (snd (create_unknown_arity_call_witnesses id is_tupled params_arity
              params returns exn a))
    = l ++ acc_facts a ∧ wit_ok id l.
Proof.
  unfold create_unknown_arity_call_witnesses. destruct is_tupled;
    [ apply tupled_witness_facts | ].
  unfold create_unknown_arity_non_tupled_call_witnesses. cbv zeta.
  set (groups := at_least_one_group _).
  destruct (FlambdaReaperCallingConventionsProofs.fresh_list_spec
              (length groups) a) as (Hf & _ & _).
  destruct (fresh_list (length groups) a) as [ws b] eqn:E.
  cbn [fst snd] in Hf. cbn [snd].
  destruct (unknown_deps_facts id returns exn (combine groups ws) b)
    as (l & Hl & Hok).
  exists l. rewrite Hl, Hf. split; [ reflexivity | exact Hok ].
Qed.

(* The preparation of code adds parameter facts only at witnesses that
   give its code id, with the code id an any source. *)
Lemma param_step_prepare_code (id : code_id) (c : code) (a : acc) :
  param_step a (prepare_code id c a).
Proof.
  unfold prepare_code.
  destruct (FlambdaReaperCallingConventionsProofs.fresh_list_spec
              (length (code_result_kinds c)) a) as (Hf1 & _ & _).
  destruct (fresh_list (length (code_result_kinds c)) a) as [rs a1] eqn:E1.
  cbn [snd] in Hf1.
  destruct (fresh a1) as [x a2] eqn:E2.
  assert (Hf2 : acc_facts a2 = acc_facts a1)
    by (unfold fresh in E2; injection E2 as _ <-; reflexivity).
  destruct (fresh a2) as [m a3] eqn:E3.
  assert (Hf3 : acc_facts a3 = acc_facts a2)
    by (unfold fresh in E3; injection E3 as _ <-; reflexivity).
  destruct (FlambdaReaperCallingConventionsProofs.fresh_list_spec
              (length (code_params_kinds c)) a3) as (Hf4 & _ & _).
  destruct (fresh_list (length (code_params_kinds c)) a3) as [ps a4] eqn:E4.
  cbn [snd] in Hf4.
  destruct (known_witness_facts id ps rs x a4) as (lk & Hk & Hkok).
  destruct (create_known_arity_call_witness id ps rs x a4) as [k a5] eqn:E5.
  cbn [snd] in Hk.
  destruct (unknown_witnesses_facts id (code_is_tupled c)
              (code_params_arity c) ps rs x a5) as (lu & Hu & Huok).
  destruct (create_unknown_arity_call_witnesses id (code_is_tupled c)
              (code_params_arity c) ps rs x a5) as [us a6] eqn:E6.
  cbn [snd] in Hu.
  assert (Hf : acc_facts
                 (add_code_dep id
                    {| cd_params := ps; cd_my_closure := m; cd_return := rs;
                       cd_exn := x; cd_known_arity_call_witness := k;
                       cd_unknown_arity_call_witnesses := us |}
                    (add_fact (Fact_any_source (Node_code_id id)) a6))
               = Fact_any_source (Node_code_id id) :: lu ++ lk
                 ++ acc_facts a).
  { cbn [acc_facts add_code_dep add_fact add_facts app].
    rewrite Hu, Hk, Hf4, Hf3, Hf2, Hf1. reflexivity. }
  split.
  - rewrite Hf. intros y Hy. right. apply in_or_app. right. apply in_or_app.
    right. exact Hy.
  - intros Hinv b i t Hin. rewrite Hf in Hin |- *.
    destruct Hin as [Hin | Hin]; [ discriminate Hin | ].
    apply in_app_or in Hin as [Hin | Hin];
      [ | apply in_app_or in Hin as [Hin | Hin] ].
    + exists id. split; [ | left; reflexivity ].
      right. apply in_or_app. left. exact (Huok _ _ _ Hin).
    + exists id. split; [ | left; reflexivity ].
      right. apply in_or_app. right. apply in_or_app. left.
      exact (Hkok _ _ _ Hin).
    + destruct (Hinv b i t Hin) as (id' & H1 & H2). exists id'.
      split; right; apply in_or_app; right; apply in_or_app; right;
        assumption.
Qed.

#[local] Hint Resolve param_step_prepare_code : par.

Lemma param_step_prepare_binding (binding : static_binding) (a : acc) :
  param_step a (prepare_binding binding a).
Proof.
  destruct binding; cbn [prepare_binding];
    [ apply param_step_prepare_code | apply param_step_refl
    | apply param_step_refl ].
Qed.


Lemma param_step_known_widget (env : traverse_env) (ap : apply_expr)
    (returns : list node) (exn : node) (a : acc) :
  param_step a (snd (make_known_arity_apply_widget env ap returns exn a)).
Proof. unfold make_known_arity_apply_widget. wauto. Qed.

Lemma param_step_unknown_apply_deps (returns : list node) (exn called : node)
    (aw : list (list simple * node)) (a : acc) :
  param_step a (unknown_arity_apply_deps returns exn called aw a).
Proof.
  revert a. induction aw as [ | [first witness] rest IH]; intros a;
    cbn [unknown_arity_apply_deps].
  - apply param_step_refl.
  - destruct rest as [ | [g nw] rest']; wauto.
Qed.

#[local] Hint Resolve param_step_known_widget param_step_unknown_apply_deps
  : par.

Lemma param_step_unknown_widget (env : traverse_env) (ap : apply_expr)
    (returns : list node) (exn : node) (a : acc) :
  param_step a (snd (make_unknown_arity_apply_widget env ap returns exn a)).
Proof. unfold make_unknown_arity_apply_widget. wauto. Qed.

Lemma param_step_add_apply (env : traverse_env) (id : code_id)
    (callee call_widget : node) (b : bool) (a : acc) :
  param_step a (add_apply env id callee call_widget b a).
Proof. unfold add_apply. wauto. Qed.

#[local] Hint Resolve param_step_unknown_widget param_step_add_apply : par.

Lemma param_step_traverse_apply (env : traverse_env) (ap : apply_expr)
    (a : acc) :
  param_step a (traverse_apply env ap a).
Proof. unfold traverse_apply, traverse_call_kind. wauto. Qed.

Lemma param_step_apply_cont_deps (env : traverse_env) (ac : apply_cont)
    (a : acc) :
  param_step a (apply_cont_deps env ac a).
Proof. unfold apply_cont_deps. wauto. Qed.

Lemma param_step_traverse_switch (env : traverse_env) (scrutinee : simple)
    (arms : list (Z * apply_cont)) (a : acc) :
  param_step a (traverse_switch env scrutinee arms a).
Proof.
  unfold traverse_switch.
  apply (param_step_trans a (cond_any_usage env scrutinee a));
    [ apply param_step_cond_any_usage | ].
  apply param_step_fold. intros [i ac] b _. apply param_step_apply_cont_deps.
Qed.

Lemma param_step_exn_handler_deps (env : traverse_env)
    (h : continuation_handler)
    (a : acc) :
  param_step a (exn_handler_deps env h a).
Proof. unfold exn_handler_deps. destruct h as [[ | p ps] md body]; wauto. Qed.

Lemma param_step_traverse :
  (∀ e env a, param_step a (traverse env e a))
  ∧ (∀ h env a, param_step a (traverse_handler env h a)).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - intros x kind d body IH env a. cbn [traverse].
    exact (param_step_trans _ _ _ (param_step_traverse_named env x d a)
             (IH _ _)).
  - intros bindings body IHc IH env a. cbn [traverse]. cbv zeta.
    eapply param_step_trans; [ | apply IH ].
    eapply param_step_trans; [ | apply param_step_fold ].
    + eapply param_step_trans; [ | apply param_step_fold ].
      * apply param_step_fold. intros b a' _. apply param_step_prepare_binding.
      * intros b a' _. apply param_step_traverse_static_binding.
    + intros [id c | id | s const] a' Hin; cbn [traverse_binding];
        [ | apply param_step_refl | apply param_step_refl ].
      destruct c as [params mc ret exn md cbody]. cbn [traverse_code].
      destruct (lookup id (acc_code_deps a')) as [cd | ];
        [ | apply param_step_refl ].
      eapply param_step_trans;
        [ | apply (IHc id (Code params mc ret exn md cbody) Hin) ].
      apply param_step_add_facts. no_par_tac.
  - intros k h body IHh IH env a. cbn [traverse]. cbv zeta.
    eapply param_step_trans; [ | apply IH ].
    eapply param_step_trans; [ | apply param_step_exn_handler_deps ].
    apply IHh.
  - intros handlers body IHh IH env a. cbn [traverse]. cbv zeta.
    eapply param_step_trans; [ | apply IH ].
    apply param_step_fold. intros [k h] a' Hin. apply (IHh k h Hin).
  - intros ap env a. apply param_step_traverse_apply.
  - intros ac env a. apply param_step_apply_cont_deps.
  - intros scrutinee arms env a. apply param_step_traverse_switch.
  - intros env a. apply param_step_refl.
  - intros params md handler IH env a. cbn [traverse_handler]. apply IH.
Qed.

Lemma param_step_add_closure_dep (code_deps : finite_map code_dep)
    (d : closure_dep) (a : acc) :
  param_step a (add_closure_dep code_deps d a).
Proof. unfold add_closure_dep. wauto. Qed.

Lemma param_step_resolve_delayed_deps (unit_symbols : list symbol) (a : acc) :
  param_step a (resolve_delayed_deps unit_symbols a).
Proof.
  unfold resolve_delayed_deps. cbv zeta.
  eapply param_step_trans; [ | apply param_step_add_facts; no_par_tac ].
  eapply param_step_trans; [ | apply param_step_fold ].
  - apply param_step_add_facts.
    intros b i t H. apply in_flat_map in H. destruct H as [d [_ H]].
    unfold apply_dep_facts, alias_for_caller in H.
    destruct (ad_function_containing_apply_expr d);
      par_split H; par_close H.
  - intros d b _. apply param_step_add_closure_dep.
Qed.
Lemma param_inv_traverse_unit (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) :
  param_inv (traverse_unit_acc flag u e).
Proof.
  unfold traverse_unit_acc. cbv zeta. cbn [fresh].
  match goal with
  | |- param_inv ?X => assert (Hw : param_step empty_acc X)
  end.
  { eapply param_step_trans; [ | apply param_step_resolve_delayed_deps ].
    eapply param_step_trans; [ | apply param_step_add_facts; no_par_tac ].
    eapply param_step_trans; [ | apply (proj1 param_step_traverse) ].
    apply (param_step_clean _ _ [Fact_any_usage (Node_made 2);
                            Fact_any_source Node_all_constants]);
      [ reflexivity | cbn; lia | no_par_tac ]. }
  apply (proj2 Hw). intros b i t [].
Qed.
